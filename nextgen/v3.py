"""V3: action-conditioned next-own-decision prediction on top of a strict V2 copy."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import ActionDecoderBlock
from .ledger_policy import LedgerPolicy
from .preview import token_loss
from .horizons import WIDTH, VERBS, TEAM_WIDTH


HORIZONS = ("chain", "return", "round")
FORECAST_SIZE = len(HORIZONS)*WIDTH + 2 * len(VERBS) + 5


class Forecast(nn.Module):
    """Independent horizon readouts; no autoregressive rollout."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        def head(size):
            return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, size))
        self.boards = nn.ModuleDict({key: head(WIDTH) for key in HORIZONS})
        self.events = head(2 * len(VERBS) + 5)
        self.error = head(len(HORIZONS))

    def forward(self, future):
        x = self.norm(future)
        raw = torch.cat([self.boards[k](x) for k in HORIZONS] + [self.events(x)], -1)
        # Predict normalized board MAE. Do not distort the latent just to fit its errors.
        uncertainty = F.softplus(self.error(x.detach()))
        return raw, uncertainty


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
        self.forecast = Forecast(width)
        self.gate = nn.Sequential(nn.Linear(width + FORECAST_SIZE + 1 + len(HORIZONS), 64),
                                  nn.SiLU(), nn.Linear(64, 4), nn.Sigmoid())
        self.score = nn.Linear(FORECAST_SIZE, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def correction(self, actions, future, value, state=None):
        raw, uncertainty = self.forecast(future)
        # Policy gradients must not train the critic or overwrite prediction targets.
        raw = raw.detach()
        boards, reply, combat, reach, events = raw.split([3*WIDTH,6,6,3,2], -1)
        reach = reach.sigmoid()
        # A return requires a handoff. The second logit models conditional return.
        reach = torch.stack((reach[...,0],reach[...,0]*reach[...,1],reach[...,2]),-1)
        features = torch.cat((boards,reply.softmax(-1),combat.softmax(-1),reach,events.sigmoid()),-1)
        current = value.detach().sigmoid()[:, None, None].expand_as(features[..., :1])
        gate = self.gate(torch.cat((actions, features, current, uncertainty.detach()), -1))
        parts = boards.unflatten(-1,(3,WIDTH))*((gate[...,:3]*reach).unsqueeze(-1))
        extra = torch.cat((reply.softmax(-1)*reach[...,0:1],combat.softmax(-1)*reach[...,0:1],
                           reach,events[...,0:1].sigmoid()*reach[...,2:3],events[...,1:].sigmoid()),-1)
        score = self.score(torch.cat((parts.flatten(-2),extra*gate[...,3:]),-1)).squeeze(-1)
        fusion = getattr(self, "fusion", None)
        if fusion is not None and fusion.enabled:
            score = score + fusion(actions, state, future, features, current, uncertainty)
        return score

    def forward(self, actions, state, keep):
        context = self.board(state)
        query = self.move(actions)
        immediate = self.blocks[0](query, context, keep)
        delta = self.future(self.blocks[1](immediate, context, keep))
        return state[:, :1] + delta, immediate


class DeckToken(nn.Module):
    """Pool only the known initial list, with duplicate cards counted by multiplicity."""
    def __init__(self, width):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(width,64), nn.SiLU(), nn.Linear(64,1))
        self.project = nn.Linear(2*width,width,bias=False)
        nn.init.zeros_(self.project.weight)

    def pool(self, x, counts):
        logits = self.attention(x).squeeze(-1).float() + counts.float().clamp_min(1).log()
        weights = logits.masked_fill(counts<=0,-1e9).softmax(-1) * (counts>0)
        return (x * weights.to(x.dtype).unsqueeze(-1)).sum(1)

    def forward(self, entities, cards, kind, side, valid, counts, keep, flags):
        from legacy.model import KINDS, SIDES
        own = valid & (kind==KINDS.index("character")+1) & (side==SIDES.index("self")+1)
        copies = counts[...,1] * keep * (counts[...,0]==0) * (flags[:,2:3]>0)
        return self.project(torch.cat((self.pool(entities,own),self.pool(cards,copies)),dim=-1))


class V3Policy(LedgerPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dynamics = Dynamics(self.cfg.width)
        self.deck_token = DeckToken(self.cfg.width)
        self.retention = nn.Linear(8,self.cfg.width,bias=False)

    @classmethod
    def from_v2(cls, state, **kwargs):
        model = cls(**kwargs)
        # Strict loading before attaching the new branch rejects partial or mixed checkpoints.
        deck, branch = model.deck_token, model.dynamics
        retention = model.retention
        del model.retention
        del model.deck_token
        del model.dynamics
        model.load_state_dict(state, strict=True)
        model.retention = retention
        model.deck_token = deck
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
        scores = scores + self.dynamics.correction(actions, future, value, state)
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


def horizon_loss(model, future, chosen, rows, *, early_scale=None):
    pred, error = model.dynamics.forecast(future[torch.arange(len(rows),device=future.device),chosen])
    pred = pred.float()
    labels = [r.get("horizons_v2", r.get("horizons_v1",{})) for r in rows]
    losses = {}
    for i,key in enumerate(HORIZONS):
        ids = [j for j,r in enumerate(labels) if key in r]
        if not ids:
            continue
        board = pred[ids,i*WIDTH:(i+1)*WIDTH]
        target = torch.zeros_like(board)
        mask = torch.zeros_like(board)
        for n,j in enumerate(ids):
            y = labels[j][key]
            if len(y) not in (TEAM_WIDTH,WIDTH):
                raise ValueError("unknown board label format")
            target[n,:len(y)] = pred.new_tensor(y)
            mask[n,:len(y)] = 1
        mae = ((board.detach()-target).abs()*mask).sum(-1)/mask.sum(-1)
        per_row = (F.smooth_l1_loss(board,target,beta=.1,reduction="none")*mask).sum(-1)/mask.sum(-1)
        if key == "round" and early_scale is not None:
            # Only downweight board targets when ending before the opponent.
            weights = pred.new_tensor([
                early_scale if not rows[j]["global"]["opp_ended_round"]
                and rows[j]["legal_actions"][rows[j]["chosen"]]["verb"] == "end_round"
                else 1. for j in ids])
            per_row = per_row * weights
        losses[key] = per_row.mean()
        losses[key] += .1 * F.mse_loss(error[ids,i].float(),mae)
    for key,start in (("reply",3*WIDTH),("combat",3*WIDTH+6)):
        ids = [j for j,r in enumerate(labels) if key in r]
        if ids:
            losses[key] = F.cross_entropy(pred[ids,start:start+6],torch.tensor([labels[j][key] for j in ids],device=pred.device))
    ids = [j for j,r in enumerate(labels) if "reach" in r]
    if ids:
        y = pred.new_tensor([labels[j]["reach"] for j in ids])
        mask = torch.ones_like(y)
        mask[:,1] = y[:,0]
        losses["reach"] = (F.binary_cross_entropy_with_logits(pred[ids,-5:-2],y,reduction="none")*mask).sum()/mask.sum()
    for key,src,col in (("first",labels,-2),("outcome",rows,-1)):
        ids = [j for j,r in enumerate(src) if key in r]
        if ids:
            losses[key] = F.binary_cross_entropy_with_logits(pred[ids,col],pred.new_tensor([src[j][key] for j in ids]))
    return losses


def supervised_step(model, teacher, pairs, catalog, *, horizons=False):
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
    result = outputs, latent, preview, labels, copy
    if horizons:
        return (*result, horizon_loss(model,future,chosen,current))
    return result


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
