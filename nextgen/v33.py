"""V3.3 adds visible card attachments to existing entity tokens."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json

import torch
from torch import nn

from .ledger import ledger_batch
from .features import RESOURCE_DIM, resource_features
from .v32 import V32Policy


@lru_cache(maxsize=2)
def character_skills(version):
    """Versioned public definitions, independent of turn, targets and request."""
    tables = json.loads(Path(__file__).with_name("character_skills.json").read_text("utf8"))
    result = {}
    for char, skills in tables[version].items():
        result[int(char)] = []
        for key, *parts in skills:
            cost = [0] * 12
            for kind, count in parts:
                cost[kind] += count
            result[int(char)].append((key, cost))
    return result


def hand_features(mods):
    """Unknown is all zeros. A known empty slot has only its last bit set."""
    if mods is None:
        return [0.] * 7
    counts = Counter()
    for item in mods:
        if isinstance(item, dict):
            counts[item["id"]] += item.get("count", 1)
        else:
            counts[item] += 1
    return [counts[201], counts[202], counts[204], int(counts[206] > 0),
            int(counts[207] > 0), int(counts[208] > 0), 1.]


def hand_batch(rows, catalog, *, indexed=False, state_only=False):
    inputs = ledger_batch(rows, catalog, indexed=indexed, state_only=state_only)
    features = torch.zeros(*inputs["enc_keep"].shape, 20)
    flags = torch.zeros(*inputs["enc_keep"].shape, RESOURCE_DIM)
    extra = torch.zeros(*inputs["enc_keep"].shape, RESOURCE_DIM)
    counters_tensor = torch.zeros_like(extra)
    skills = []
    links = {}
    definitions = character_skills(catalog.rules) if getattr(catalog, "rules", None) else {}
    for i, row in enumerate(rows):
        refs = {obj.get("ref"): j for j, obj in enumerate(row["entities"], 1)}
        skills.append([])
        # Independent of request validity, including phases with no action request.
        for key, cost in row.get("state_costs", ()):
            if isinstance(key, int):
                skills[i].append((key, None, None, cost, 0))
            elif cost is not None:
                features[i, refs[key], 7:] = torch.tensor([*cost, 1])
        # Live prices alone do not prove affordability, validity, or action speed.
        for key, cost in row.get("_capture_meta", {}).get("visible_quotes", ()):
            if isinstance(key, int):
                skills[i].append((key, None, "live", cost, 0))
            else:
                extra[i, refs[key], :12] = torch.tensor(cost)
                extra[i, refs[key], 12] = 1.
        prices = {}
        for kind, key, status, flag, cost in row.get("planning", ()):
            if kind == "use_skill":
                skills[i].append((key,status,flag,cost,0))
                continue
            dst = extra[i, refs[key]]
            if kind == "elemental_tuning":
                dst[23 + status] = 1.
                dst[30 + int(flag)] = 1.
                continue
            dst[14 + status] = 1.
            dst[21 + int(flag)] = 1.
            # The final payable quote takes priority over a rejected rule cost.
            if kind == "switch_active" or "quote" not in row.get("card_details", {}).get(key, {}):
                prices.setdefault(key, set()).add(tuple(cost))
        for index, targets in row.get("planning_targets", ()):
            kind, key, status, flag, cost = row["planning"][index]
            slot = 0
            if kind == "play_card":
                card = row["entities"][refs[key]-1]
                key = card["card_id"]
                slot = card["features"]["slot"] + 1
            for order, target in enumerate(targets, 1):
                links[i, len(skills[i])] = (slot, order, len(targets))
                skills[i].append((key, status, flag, cost, refs[target]))
        for key, costs in prices.items():
            if len(costs) == 1:
                extra[i, refs[key], :12] = torch.tensor(next(iter(costs)))
        # Keep missing context in older recordings distinct from a known zero.
        context = row.get("decision_context")
        if context is not None:
            for key in ("engine_phase", "turn_is_self", "self_ended"):
                value = int(context[key])
                extra[i, 0].add_(torch.tensor(resource_features(
                    dict(name=f"decision/{key}/{value}", value=value))))
        native = row.get("own_modifiers")
        captured = row.get("_capture_meta", {}).get("hand_mods", {})
        for j, obj in enumerate(row["entities"], 1):
            if obj["kind"] == "character":
                for key, cost in definitions.get(obj.get("card_id"), ()):
                    skills[i].append((key, None, None, cost, j))
            detail = row.get("card_details", {}).get(obj.get("ref"), {})
            # Character tags and card tags use different bit namespaces.
            if "tags" in detail:
                start, width = (0, 5) if obj["kind"] == "character" else (5, 2)
                for bit in range(width):
                    flags[i,j,start+bit] = (detail["tags"] >> bit) & 1
            if "equipment" in detail and 0 <= detail["equipment"] < 8:
                flags[i,j,7+detail["equipment"]] = 1
            mods = detail.get("mods")
            if obj["kind"] == "hand_card":
                if obj["side"] != "self":
                    continue
                slot = obj["features"].get("slot", -1)
                if slot < 0:
                    continue
                mods = (native[slot] if native is not None and slot < len(native)
                        else mods if mods is not None else captured.get(slot, captured.get(str(slot))))
            if mods is not None:
                features[i, j, :7] = torch.tensor(hand_features(mods))
            if not detail and not mods:
                continue

            def add(name, value):
                code = resource_features(dict(name=name, value=value))
                counters_tensor[i, j].add_(torch.tensor(code) * (1 + abs(value)))
            if obj["kind"] == "hand_card" and "quote" in detail:
                quote = detail["quote"]
                # Same fixed coordinates for every card, including a known free quote.
                extra[i, j, :12] += torch.tensor(quote["cost"])
                extra[i, j, 12] += 1.
                if quote.get("playable") is not None:
                    extra[i, j, 13] += 1. if quote["playable"] else -1.
            if detail.get("per_round"):
                add("has_usage_per_round", 1)
            for key, count in detail.get("counters", {}).items():
                add(f"description/{key}", count)
            for mod, counters in zip(detail.get("mods", ()), detail.get("attachment_counters", ())):
                for token, value in counters.items():
                    add(f"attachment/{mod['id']}/{token}", value)
            for m in mods or ():
                key = m["id"] if isinstance(m, dict) else m
                if key not in (201, 202, 204, 206, 207, 208):
                    add(f"attachment/{key}", m.get("count", 1) if isinstance(m, dict) else 1)
                if isinstance(m, dict):
                    for token, value in m.get("tokens", {}).items():
                        add(f"attachment/{key}/{token}", value)
    inputs["entity_flags"] = flags
    inputs["entity_counters"] = counters_tensor
    inputs["card_extra"] = extra
    inputs["hand_state"] = features
    size = max(1, max(map(len,skills)))
    ids = torch.zeros(len(rows),size,dtype=torch.long)
    owners = torch.zeros_like(ids)
    info = torch.zeros(len(rows),size,RESOURCE_DIM)
    for i, items in enumerate(skills):
        for j,(key,status,fast,cost,owner) in enumerate(items):
            owners[i,j] = owner
            ids[i,j] = catalog.position(key) if catalog is not None else 0
            if catalog is not None and key not in catalog.index:
                # Stable fallback identity for missing text vectors. No invented text.
                for bit in range(6):
                    info[i,j,26+bit] = 1 if key & (1 << bit) else -1
            if fast == "live":
                info[i,j,:12] = torch.tensor(cost)
                info[i,j,25] = 1.
                continue
            if status is None:
                # Separate basis for definition costs and live quotes, same skill ID.
                info[i,j,24] = 1.
                if cost is not None:
                    info[i,j,25] = 1.
                    info[i,j,12:24] = torch.tensor(cost)
                continue
            if (i,j) in links:
                slot, order, size = links[i,j]
                info[i,j,21:25] = torch.tensor([1, slot, order, size])
            info[i,j,:12] = torch.tensor(cost)
            info[i,j,12+status] = 1.
            info[i,j,19+int(fast)] = 1.
    inputs["skill_card"] = ids.unsqueeze(-1) if indexed else (
        catalog.features[ids] if catalog is not None else ids.unsqueeze(-1))
    inputs["skill_info"] = info
    inputs["skill_owner"] = owners
    if not state_only and any("public_step" in row for row in rows):
        effects = torch.zeros(*inputs["act_keep"].shape, 43)
        for index, row in enumerate(rows):
            if "public_step" not in row:
                continue
            if len(row["public_step"]) != len(row["legal_actions"]):
                raise ValueError("visible preview alignment")
            for action, step in enumerate(row["public_step"]):
                if step is not None:
                    effects[index, action, 0] = 1
                    effects[index, action, 1:] = torch.tensor(step).reshape(42)
        inputs["public_step"] = effects
    return inputs


class V33Policy(V32Policy):
    batch_inputs = staticmethod(hand_batch)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hand_projection = nn.Linear(20, self.cfg.width, bias=False)
        self.detail_gain = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.hand_projection.weight)

    def enable_direct_inputs(self):
        if hasattr(self, "detail_projection"):
            return
        self.detail_gain.requires_grad_(False)
        self.detail_projection = nn.Parameter(self.resource.weight.new_zeros(
            self.cfg.width, 4 * RESOURCE_DIM))

    def enable_public_step(self):
        if not hasattr(self, "step_projection"):
            self.step_projection = nn.Parameter(self.resource.weight.new_zeros(self.cfg.width, 43))

    def load_state_dict(self, state_dict, *args, **kwargs):
        if "step_projection" in state_dict:
            self.enable_public_step()
        elif hasattr(self, "step_projection"):
            state_dict = dict(state_dict, step_projection=torch.zeros_like(self.step_projection))
        if "detail_projection" in state_dict:
            self.enable_direct_inputs()
        elif hasattr(self, "detail_projection") and "detail_gain" in state_dict:
            # Fold the previous scalar and output permutations into ordinary
            # input columns once. Skills are projected before card binding.
            w = state_dict["resource.weight"] * state_dict["detail_gain"]
            state_dict = dict(state_dict, detail_projection=torch.cat(
                [w.roll(1, 0), w.roll(2, 0), w, w], dim=1))
        return super().load_state_dict(state_dict, *args, **kwargs)

    def inherit(self, state):
        if "hand_projection.weight" in state:
            raise ValueError("Expected V3.2 parent")
        self.load_state_dict({**state, "detail_gain": torch.zeros_like(self.detail_gain), "hand_projection.weight": torch.zeros_like(self.hand_projection.weight)}, strict=True)
