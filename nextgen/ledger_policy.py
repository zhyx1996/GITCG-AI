"""V2 from scratch. No temporal embeddings or trainable card IDs."""
import torch
from torch import nn

from legacy.model import AF, EF, KINDS, SIDES, ELEMENTS, PHASES, VERBS
from .catalog import TEXT, STRUCT
from .decoder import ActionDecoderBlock
from .features import RESOURCE_DIM
from .ledger import ledger_batch
from .policy import Config, gather, scale
from .preview import PreviewFeedback, PreviewHead


class StreamLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.read = nn.Linear(2 * width, 2)
        self.write = nn.Linear(width, 2)
        self.block = ActionDecoderBlock(width, heads)
        nn.init.xavier_uniform_(self.block.project.weight, gain=0.5)
        nn.init.xavier_uniform_(self.block.down.weight, gain=0.5)

    def forward(self, streams, keep):
        mix = self.read(streams.flatten(-2)).softmax(-1)
        merged = (streams * mix.unsqueeze(-1)).sum(-2)
        update = self.block(merged, merged, keep) - merged
        return streams + self.write(merged).sigmoid().unsqueeze(-1) * update.unsqueeze(-2)


class LedgerPolicy(nn.Module):
    batch_inputs = staticmethod(ledger_batch)

    def __init__(self, cfg=Config(width=384, heads=8, layers=8, dropout=0.)):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        def embedding(items):
            return nn.Embedding(len(items)+1, width, padding_idx=0)
        self.kind = embedding(KINDS)
        self.side = embedding(SIDES)
        self.element = embedding(ELEMENTS)
        self.phase = embedding(PHASES)
        self.verb = embedding(VERBS)
        self.text = nn.Linear(TEXT, width, bias=False)
        self.structure = nn.Linear(STRUCT, width, bias=False)
        self.card_norm = nn.RMSNorm(width)
        self.entity_num = nn.Linear(2*len(EF), width)
        self.action_num = nn.Linear(2*len(AF), width)
        self.base_effect = nn.Linear(6, width, bias=False)
        self.resource = nn.Linear(RESOURCE_DIM, width, bias=False)
        self.ledger_flags = nn.Linear(6, width)
        self.ledger_counts = nn.Linear(9, width)
        self.encoder = nn.ModuleList(StreamLayer(width, cfg.heads) for _ in range(cfg.layers))
        self.merge = nn.Sequential(nn.Linear(2*width, width), nn.RMSNorm(width))
        self.query = nn.Linear(3*width, width)
        self.target_step = nn.GRUCell(width, width)
        self.decoder = nn.ModuleList(ActionDecoderBlock(width, cfg.heads) for _ in range(2))
        for block in self.decoder:
            nn.init.xavier_uniform_(block.project.weight, gain=0.5)
            nn.init.xavier_uniform_(block.down.weight, gain=0.5)
        self.feedback = PreviewFeedback(width, PreviewHead(width))
        self.policy = nn.Sequential(nn.RMSNorm(width), nn.Linear(width,width), nn.SiLU(), nn.Linear(width,1))
        self.value = nn.Sequential(nn.Linear(width,width), nn.SiLU(), nn.Linear(width,1))
        self.public_count = nn.Linear(width,11)

    def cards(self, features):
        return self.card_norm(self.text(features[..., :TEXT]) + self.structure(scale(features[..., TEXT:])))

    def forward(self, enc, enc_num, enc_keep, act, act_num, act_keep, entity_card,
                move_card, targets, res_owner, res_num, ledger_card, ledger_counts,
                ledger_keep, ledger_flags, base_effect, act_resource=None, option_vectors=None, retained=None, *, hand_state=None, entity_flags=None, entity_counters=None, card_extra=None, skill_card=None, skill_info=None, skill_owner=None, public_step=None, return_tokens=False, use_feedback=True):
        kind, side, element, _, phase = enc.unbind(-1)
        entity_vectors = self.cards(entity_card)
        deck_vectors = self.cards(ledger_card)
        board = (self.kind(kind) + self.side(side) + self.element(element) + self.phase(phase)
                 + self.entity_num(scale(enc_num)) + entity_vectors)
        if hand_state is not None:
            board = board + self.hand_projection(hand_state)
        direct = getattr(self, "detail_projection", None)
        if direct is not None:
            # Same log scaling as enc_num. Skills have separate owner indices.
            fields = (entity_flags, entity_counters, card_extra)
            if any(v is not None for v in fields):
                numeric = torch.cat([(v if i == 0 else scale(v)) if v is not None else board.new_zeros(
                    *board.shape[:-1], RESOURCE_DIM) for i, v in enumerate(fields)], dim=-1)
                board = board + nn.functional.linear(numeric, direct[:, :-RESOURCE_DIM])
        else:
            if entity_flags is not None:
                # Distinct output coordinates keep the shared projection from
                # collapsing flags, counters and prices onto the same basis.
                board = board + self.detail_gain * self.resource(entity_flags).roll(1, -1)
            if entity_counters is not None:
                board = board + self.detail_gain * self.resource(scale(entity_counters)).roll(2, -1)
            if card_extra is not None:
                board = board + self.detail_gain * self.resource(scale(card_extra))
        if skill_info is not None:
            # Bind each current cost and availability to its skill before pooling.
            # Bias-free projections leave padding and legacy rows at zero.
            info = (self.resource(scale(skill_info)) if direct is None else
                    nn.functional.linear(scale(skill_info), direct[:, -RESOURCE_DIM:]))
            vectors = info * (1 + self.cards(skill_card))
            # Slot zero holds the initiative snapshot and request. Static skills
            # belong to their character, including inactive and defeated slots.
            if skill_owner is None:
                skill_owner = torch.zeros_like(skill_info[..., 0], dtype=torch.long)
            summary = vectors.new_zeros(board.shape).scatter_add(
                1, skill_owner.long().unsqueeze(-1).expand_as(vectors), vectors)
            board = board + (self.detail_gain * summary if direct is None else summary)
        board[:, 0] = board[:, 0] + self.ledger_flags(ledger_flags)
        if hasattr(self, "deck_token"):
            deck = self.deck_token(entity_vectors, deck_vectors,
                                   kind, side, enc_keep, ledger_counts, ledger_keep, ledger_flags)
            board[:, 0] = board[:, 0] + deck
        resources = self.resource(scale(res_num)) + gather(board, res_owner)
        cards = deck_vectors + self.ledger_counts(scale(ledger_counts))
        keep = torch.cat((enc_keep, res_owner.ne(0), ledger_keep), 1)
        tokens = torch.cat((board, resources, cards), 1)
        streams = tokens.unsqueeze(-2).expand(-1,-1,2,-1)
        for layer in self.encoder:
            streams = layer(streams, keep)
        state = self.merge(streams.flatten(-2))
        global_state = state[:,0]
        value = self.value(global_state).squeeze(-1)
        count = self.public_count(global_state)
        if not act.size(1):
            if return_tokens:
                raise ValueError("preview requires actions")
            return None, value, count
        verb, source, _, element, _ = act.unbind(-1)
        if option_vectors is not None:
            move_card = move_card.clone()
            move_card[..., :512] += option_vectors
        move = self.verb(verb) + self.element(element) + self.cards(move_card) + self.action_num(scale(act_num))
        if public_step is not None and hasattr(self, "step_projection"):
            move = move + torch.nn.functional.linear(public_step, self.step_projection)
        if retained is not None and hasattr(self, "retention"):
            move = move + self.retention(retained / 8)
        move = move + self.base_effect(scale(base_effect))
        if act_resource is not None:
            move = move + self.resource(scale(act_resource))
        actions = self.query(torch.cat((global_state[:,None].expand_as(move), gather(state,source), move),-1))
        for target in targets.unbind(-1):
            update = self.target_step(gather(state,target).flatten(0,1), actions.flatten(0,1)).reshape_as(actions)
            actions = torch.where(target[...,None].ne(0),update,actions)
        for layer in self.decoder:
            actions = layer(actions,state,keep)
        scores = self.policy(actions).squeeze(-1)
        if use_feedback:
            scores = scores + self.feedback(actions,state,kind,side)
        output = scores.masked_fill(~act_keep,-torch.inf), value, count
        return (output, actions, state) if return_tokens else output
