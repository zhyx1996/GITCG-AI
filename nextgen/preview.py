"""Visible Piovium action previews and legacy training labels."""
import torch
from torch import nn
from torch.nn import functional as F

from baseline.baseline import proto_dict
from .policy import gather

FIELDS = ("hp_lost", "hp_restored", "energy_delta", "defeated", "aura_changed",
          "reaction", "switched_in")
SLOTS = tuple(f"{side}/character/{i}" for side in ("self", "opponent") for i in range(3))


def label(events, chars):
    """Predict the displayed mutations, never the hidden or actual future state."""
    if not events or any("preview_hint" in e for e in events):
        return None
    slots = {c["id"]: i for i, c in enumerate(chars)}
    if len(slots) != 6:
        raise ValueError("expected six distinct characters")
    result = [[0] * len(FIELDS) for _ in chars]
    for event in events:
        kind, m = next(iter(event.items()))
        if kind not in ("damage", "apply_aura", "modify_entity_var", "switch_active"):
            continue
        idx = slots.get(m.get("target_id", m.get("entity_id", m.get("character_id"))))
        if idx is None:
            if kind == "modify_entity_var":
                continue  # summon, equipment, status etc.
            return None
        y, char = result[idx], chars[idx]
        if kind == "damage":
            # Proto3 omits zero, including lethal new_health. Do not count
            # modify_entity_var(health) again. Overkill is capped at actual HP.
            delta = m.get("new_health", 0) - m.get("old_health", 0)
            y[0] += max(-delta, 0)
            y[1] += max(delta, 0)
        if kind in ("damage", "apply_aura"):
            y[5] |= int("reaction_type" in m)
        elif kind == "switch_active":
            y[6] = 1
        elif kind == "modify_entity_var":
            name, value = m["variable_name"], m.get("variable_value", 0)
            if name == "energy":
                y[2] = value - char.get("energy", 0)
            elif name == "alive":
                y[3] = int(not value and not char.get("defeated"))
            elif name == "aura":
                y[4] = int(value != char.get("aura", 0))
    return result


try:
    from ._public_step import project
except ImportError:
    project = label


def live_steps(previews, obs, seat):
    chars = [char for side in (seat, 1-seat) for char in obs["player"][side]["character"]]
    return [project(events, chars) for events in previews]


def extract(request, obs, seat):
    chars = [c for s in (seat, 1-seat) for c in obs["player"][s]["character"]]
    return [label([proto_dict(p) for p in a.preview], chars)
            for a in request.action if a.validity == 0]


class PreviewHead(nn.Module):
    """Separate weights. A shared MLP scores each action-character pair."""
    def __init__(self, width=256):
        super().__init__()
        self.action = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        self.character = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        self.output = nn.Sequential(nn.GELU(), nn.Linear(128, len(FIELDS)))

    def forward(self, actions, tokens, slots):
        return self.output(self.action(actions)[:, :, None] +
                           self.character(gather(tokens, slots))[:, None])


class PreviewFeedback(nn.Module):
    """Condition score adjustments on predicted effects at each character."""
    def __init__(self, width, head):
        super().__init__()
        self.head = head
        self.character = nn.Linear(width, 32)
        self.action = nn.Linear(width, 32)
        self.effects = nn.Linear(len(FIELDS), 32, bias=False)
        self.score = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, actions, tokens, kind, side):
        from legacy.model import KINDS, SIDES
        character = kind.eq(KINDS.index("character") + 1)
        positions = torch.arange(kind.size(1), device=kind.device).expand_as(kind)
        slots = torch.cat([
            positions.masked_fill(~(character & side.eq(SIDES.index(team)+1)), kind.size(1))
            .topk(3, largest=False).values for team in ("self", "opponent")
        ], dim=1)
        with torch.no_grad():
            prediction = self.head(actions, tokens, slots.clamp_max(kind.size(1)-1))
            features = torch.cat((prediction[..., :3], prediction[..., 3:].sigmoid()), -1)
        context = self.character(gather(tokens, slots.clamp_max(kind.size(1)-1)))[:, None]
        gate = torch.sigmoid(context + self.action(actions)[:, :, None])
        delta = self.score((gate * self.effects(features)).sum(2)).squeeze(-1)
        return delta.masked_fill(slots.ge(kind.size(1)).any(1, keepdim=True), 0.)


def supervised(policy, head, inputs, rows):
    """Return unchanged policy outputs, auxiliary loss and number of labeled moves."""
    outputs, actions, tokens = policy(**inputs, return_tokens=True)
    return token_loss(outputs, actions, tokens, head, inputs, rows)


def token_loss(outputs, actions, tokens, head, inputs, rows):
    """Compute auxiliary labels without repeating the policy forward."""
    keep = inputs["act_keep"]
    expected = [len(row["legal_actions"]) for row in rows]
    if keep.sum(1).tolist() != expected:
        raise ValueError("preview batch mismatch")
    slots, indices, labels = [], [], []
    for b, row in enumerate(rows):
        refs = {e["ref"]: i for i, e in enumerate(row["entities"], 1)}
        slots.append([refs[key] for key in SLOTS])
        if "preview_v1" not in row:
            continue
        if len(row["preview_v1"]) != expected[b]:
            raise ValueError("preview length mismatch")
        for j, target in enumerate(row["preview_v1"]):
            if target is not None:
                indices.append((b, j))
                labels.append(target)
    if not labels:
        return outputs, actions.new_zeros(()), 0
    pred = head(actions, tokens, torch.tensor(slots, device=actions.device))
    b, j = torch.tensor(indices, device=actions.device).unbind(1)
    pred = pred[b, j].float()
    y = pred.new_tensor(labels)
    if y.shape != pred.shape or not torch.isfinite(y).all():
        raise ValueError("invalid preview targets")
    numeric = F.smooth_l1_loss(pred[..., :3], y[..., :3])
    binary = F.binary_cross_entropy_with_logits(pred[..., 3:], y[..., 3:])
    return outputs, numeric + binary, len(labels)
