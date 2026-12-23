"""Fixed-width features and variable-length action sets. No trainable definition IDs."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from legacy.model import EF, AF, KINDS, SIDES, ELEMENTS, PHASES, VERBS
from .features import WINDOW, RESOURCE_DIM
from .history import KINDS as EVENT_TYPES
from .catalog import TEXT, STRUCT


@dataclass(frozen=True)
class Config:
    width: int = 256
    heads: int = 8
    layers: int = 6
    dropout: float = .1


def scale(x):
    return x.sign() * torch.log1p(x.abs())


def gather(tokens, indexes):
    return tokens.gather(1, indexes[..., None].expand(-1, -1, tokens.size(-1)))


class Policy(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width

        def embed(items):
            return nn.Embedding(len(items)+1, d, padding_idx=0)

        def block():
            return nn.TransformerEncoderLayer(d, cfg.heads, 4*d, cfg.dropout,
                                             activation="gelu", batch_first=True, norm_first=True)

        self.kind, self.side, self.phase = embed(KINDS), embed(SIDES), embed(PHASES)
        self.verb, self.element = embed(VERBS), embed(ELEMENTS)
        self.text = nn.Linear(TEXT, d, bias=False)
        self.structure = nn.Linear(STRUCT, d, bias=False)
        self.card_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.entity_num = nn.Linear(2*len(EF), d)
        self.action_num = nn.Linear(2*len(AF), d)
        self.age = nn.Embedding(WINDOW, d)
        self.opponent = nn.Embedding(len(EVENT_TYPES), d, padding_idx=0)
        self.past_roles = nn.Linear(3*d, d)
        self.resource = nn.Linear(RESOURCE_DIM, d)
        self.encoder = nn.TransformerEncoder(block(), cfg.layers, norm=nn.LayerNorm(d),
                                             enable_nested_tensor=False)
        # Each ordered target updates the candidate representation.
        self.query = nn.Linear(3*d, d)
        self.target_step = nn.GRUCell(d, d)
        self.cross = nn.MultiheadAttention(d, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.query_norm = nn.LayerNorm(d)
        self.compare = block()
        self.policy = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.public_count = nn.Linear(d, 11)
        self.critic = None
        self.feedback = None
        self.decoder = nn.ModuleList()

    def enable_v2(self, head):
        from .decoder import ActionDecoderBlock
        if self.decoder:
            raise ValueError("V2 already enabled")
        self.enable_feedback(head)
        self.decoder.extend(ActionDecoderBlock(self.cfg.width, self.cfg.heads) for _ in range(2))
        self.decoder.to(self.kind.weight).train(self.training).requires_grad_(self.kind.weight.requires_grad)

    def enable_feedback(self, head):
        from .preview import PreviewFeedback
        self.feedback = PreviewFeedback(self.cfg.width, deepcopy(head)).to(self.kind.weight)
        self.feedback.train(self.training).requires_grad_(self.kind.weight.requires_grad)

    def split_value(self):
        if self.critic is not None or len(self.encoder.layers) < 3:
            raise ValueError("expected an unsplit encoder with at least three layers")
        self.critic = deepcopy(self.encoder.layers[-2:])
        self.critic_norm = deepcopy(self.encoder.norm)

    def restore(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.restore_state(state)

    def restore_state(self, state):
        from .preview import PreviewHead
        if "critic_norm.weight" in state and self.critic is None:
            self.split_value()
        if "decoder.0.project.weight" in state:
            if not self.decoder:
                self.enable_v2(PreviewHead(self.cfg.width))
        else:
            self.decoder = nn.ModuleList()
        if "feedback.score.weight" in state:
            if self.feedback is None:
                self.enable_feedback(PreviewHead(self.cfg.width))
        else:
            self.feedback = None
        self.load_state_dict(state)

    def cards(self, features):
        x = self.card_norm(self.text(features[..., :TEXT]))
        return x + self.structure(scale(features[..., TEXT:]))

    def encode(self, tokens, keep):
        if self.critic is None:
            x = self.encoder(tokens, src_key_padding_mask=~keep)
            return x, x[:, 0]
        for layer in self.encoder.layers[:-2]:
            tokens = layer(tokens, src_key_padding_mask=~keep)
        critic_tokens = tokens
        for layer in self.critic:
            critic_tokens = layer(critic_tokens, src_key_padding_mask=~keep)
        value_input = self.critic_norm(critic_tokens[:, 0])
        x = tokens
        for layer in self.encoder.layers[-2:]:
            x = layer(x, src_key_padding_mask=~keep)
        return self.encoder.norm(x), value_input

    def forward(self, enc, enc_num, enc_keep, act, act_num, act_keep, entity_card,
                move_card, targets, hist_verb, hist_cards, hist_num, res_owner, res_num, opp_kind, opp_card,
                act_resource=None, *, return_tokens=False, use_feedback=True):
        kind, side, elem, _, phase = enc.unbind(-1)
        board = (self.kind(kind) + self.side(side) + self.element(elem) + self.phase(phase)
                 + self.entity_num(scale(enc_num)) + self.cards(entity_card))
        history = (self.verb(hist_verb) + self.action_num(scale(hist_num))
                   + self.past_roles(self.cards(hist_cards).flatten(-2))
                   + self.age(torch.arange(hist_verb.size(1), device=enc.device)))
        resources = self.resource(scale(res_num)) + gather(board, res_owner)
        opponent = (self.opponent(opp_kind) + self.cards(opp_card)
                    + self.age(torch.arange(opp_kind.size(1), device=enc.device)))
        keep = torch.cat((enc_keep, hist_verb.ne(0), res_owner.ne(0), opp_kind.ne(0)), 1)
        tokens = torch.cat((board, history, resources, opponent), 1)
        x, value_input = self.encode(tokens, keep)
        g = x[:, 0]
        value_logits = self.value(value_input).squeeze(-1)
        if act.size(1) == 0:
            if return_tokens:
                raise ValueError("preview requires action candidates")
            return None, value_logits, self.public_count(g)
        verb, src, _, element, _ = act.unbind(-1)
        move = (self.verb(verb) + self.element(element) + self.cards(move_card)
                + self.action_num(scale(act_num)))
        if act_resource is not None:
            move = move + F.linear(scale(act_resource), self.resource.weight)
        query = self.query(torch.cat((g[:, None].expand_as(move), gather(x, src), move), -1))
        for target in targets.unbind(-1):
            update = self.target_step(gather(x, target).flatten(0, 1),
                                      query.flatten(0, 1)).reshape_as(query)
            query = torch.where(target[..., None].ne(0), update, query)
        context = self.cross(self.query_norm(query), x, x, key_padding_mask=~keep, need_weights=False)[0]
        actions = self.compare(query + context, src_key_padding_mask=~act_keep)
        for layer in self.decoder:
            actions = layer(actions, x, keep)
        logits = self.policy(actions).squeeze(-1).masked_fill(~act_keep, -torch.inf)
        if self.feedback is not None and use_feedback:
            logits = logits + self.feedback(actions, x, kind, side)
        outputs = logits, value_logits, self.public_count(g)
        if return_tokens:
            return outputs, actions, x
        return outputs


def losses(output, rows, *, aux_weight=.1):
    """Explicit demonstration weights affect imitation only. Missing future counts are masked."""
    scores, values, forecast = output
    device = scores.device
    chosen = torch.tensor([r["chosen"] for r in rows], device=device, dtype=torch.long)
    if any(type(r["chosen"]) is not int or not 0 <= r["chosen"] < len(r["legal_actions"])
           or r["outcome"] not in (0, .5, 1) for r in rows):
        raise ValueError("invalid label")
    weights = scores.new_tensor([r.get("imitation_weight", 1.) for r in rows])
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid imitation weights")
    imitation = (F.cross_entropy(scores, chosen, reduction="none") * weights).mean()
    value = F.binary_cross_entropy_with_logits(values, values.new_tensor([r["outcome"] for r in rows]))
    counts = torch.tensor([r.get("next_public_count", -1) for r in rows], device=device)
    aux = F.cross_entropy(forecast, counts, ignore_index=-1, reduction="sum") / (counts >= 0).sum().clamp_min(1)
    return dict(total=imitation + .5*value + aux_weight*aux, imitation=imitation, value=value, auxiliary=aux)
