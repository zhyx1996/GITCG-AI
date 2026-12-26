"""V3: action-conditioned next-own-decision prediction on top of a strict V2 copy."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import ActionDecoderBlock
from .ledger_policy import LedgerPolicy
from .preview import token_loss


class Dynamics(nn.Module):
    def __init__(self, width, hidden=192):
        super().__init__()
        self.board = nn.Linear(width, hidden)
        self.move = nn.Linear(width, hidden)
        self.blocks = nn.ModuleList(ActionDecoderBlock(hidden, 4) for _ in range(2))
        for block in self.blocks:
            nn.init.xavier_uniform_(block.project.weight, gain=.5)
            nn.init.xavier_uniform_(block.down.weight, gain=.5)
        self.future = nn.Sequential(nn.RMSNorm(hidden), nn.Linear(hidden, width))
        nn.init.normal_(self.future[-1].weight, std=1e-4)
        nn.init.zeros_(self.future[-1].bias)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, actions, state, keep):
        context = self.board(state)
        query = self.move(actions)
        immediate = self.blocks[0](query, context, keep)
        delta = self.future(self.blocks[1](immediate, context, keep))
        return state[:, :1] + delta, immediate


class V3Policy(LedgerPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dynamics = Dynamics(self.cfg.width)

    @classmethod
    def from_v2(cls, state, **kwargs):
        model = cls(**kwargs)
        # Strict loading before attaching the new branch rejects partial or mixed checkpoints.
        branch = model.dynamics
        del model.dynamics
        model.load_state_dict(state, strict=True)
        model.dynamics = branch
        return model

    def forward(self, *, return_tokens=False, return_future=False, use_feedback=False,
                use_dynamics=True, **inputs):
        if use_feedback:
            raise ValueError("V3 preview is training-only")
        if not inputs['act'].size(1) or not use_dynamics:
            if return_future:
                raise ValueError('future predictions require actions and dynamics')
            return super().forward(**inputs, return_tokens=return_tokens, use_feedback=use_feedback)
        outputs, actions, state = super().forward(**inputs, return_tokens=True, use_feedback=use_feedback)
        keep = torch.cat((inputs['enc_keep'], inputs['res_owner'].ne(0), inputs['ledger_keep']), 1)
        future, immediate = self.dynamics(actions, state, keep)
        scores, value, count = outputs
        scores = scores + self.dynamics.score(future).squeeze(-1)
        result = (scores.masked_fill(~inputs['act_keep'], -torch.inf), value, count)
        if return_tokens:
            # Reuse the projection on the first block for immediate labels only.
            result = result, actions + self.dynamics.future(immediate), state
        return (result, future) if return_future else result


def future_loss(predictions, chosen, keep, next_global):
    """Only the executed action has a target. Omit terminal or missing transitions."""
    if chosen.shape != (len(predictions),) or next_global.shape != predictions[:, 0].shape:
        raise ValueError('misaligned transition batch')
    idx = torch.arange(len(chosen), device=predictions.device)
    if (chosen < 0).any() or (chosen >= keep.size(1)).any() or not keep[idx, chosen].all():
        raise ValueError('invalid executed action')
    return 1 - F.cosine_similarity(predictions[idx, chosen].float(),
                                   next_global.detach().float(), dim=-1).mean()


def transitions(rows):
    """One complete game of ordered arena decisions. Never pair across gaps."""
    previous = {}
    game = None
    pairs = []
    for step, row in enumerate(rows):
        meta = row['provenance']
        if step == 0:
            game = meta['game']
        seat = meta['seat']
        if meta['game'] != game or meta['step'] != step or seat not in (0, 1):
            raise ValueError('expected one contiguous game')
        if seat in previous:
            pairs.append((previous[seat], row))
        previous[seat] = row
    return pairs


def supervised_step(model, teacher, pairs, catalog):
    """Train against a fixed V2 target encoder. Future observations never enter policy."""
    device = next(model.parameters()).device
    def encode(rows):
        return {k: v.to(device) for k, v in model.batch_inputs(rows, catalog).items()}
    current, following = zip(*pairs)
    with torch.no_grad():
        _, _, target = teacher(**encode(following), return_tokens=True, use_feedback=False)
    inputs = encode(current)
    chosen = torch.tensor([row['chosen'] for row in current], device=device)
    (outputs, actions, state), future = model(**inputs, return_future=True, return_tokens=True)
    _, preview, labels = token_loss(outputs, actions, state, model.feedback.head, inputs, current)
    latent = future_loss(future, chosen, inputs['act_keep'], target[:, 0])
    copy = 1 - F.cosine_similarity(state[:, 0].detach(), target[:, 0]).mean()
    return outputs, latent, preview, labels, copy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    state = torch.load(args.source, map_location='cpu', weights_only=True)
    model = V3Policy.from_v2(state)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with args.dest.open('xb') as output:
        torch.save(model.state_dict(), output)
    print('total', sum(p.numel() for p in model.parameters()),
          'added', sum(p.numel() for p in model.dynamics.parameters()))


if __name__ == '__main__':
    main()
