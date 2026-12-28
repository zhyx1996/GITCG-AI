"""V3.1: lightweight joint action/payment policy; legacy rows keep base indices."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .payments import PAY_WIDTH
from .v3 import V3Policy
from .horizons import WIDTH

# Eight remaining dice, next legal skill/card/switch, end phase public board,
# own 4 supports + both sets of 4 summons (present, visible progress).
RESOURCE_SIZE = 8 + 3 + WIDTH + 12*2
WEIGHTS = {"chain":1., "resource":.9, "settlement":.9, "progress":.8, "round":.7,
           "return":.5, "skill":.4, "first":.15, "reply":.1, "combat":.1, "outcome":.1, "reach":.1}


def add_payments(rows, inputs):
    # A batch may include non-action decisions with one identity mapping per option.
    if not any("pay31" in r for r in rows):
        return
    width, = {len(plan[2]) for r in rows for plan in r.get("pay31",())}
    plans = [r.get("pay31") or [(i, [], [-1]*width, 0.)
             for i in range(len(r["legal_actions"]))] for r in rows]
    n = max(map(len, plans))
    data = torch.zeros(len(rows), n, width+2)
    keep = torch.zeros(len(rows), n, dtype=torch.bool)
    for i, plan in enumerate(plans):
        data[i,:len(plan)] = torch.tensor([[base, prior, *f] for base, _, f, prior in plan])
        keep[i,:len(plan)] = True
    inputs.update(pay_data=data, pay_keep=keep)


class V31Policy(V3Policy):
    def __init__(self):
        super().__init__()
        w = self.cfg.width
        self.payment = nn.ModuleDict({
            "context": nn.Linear(w, 64),
            "features": nn.Linear(PAY_WIDTH, 64),
            "score": nn.Linear(64, 1, bias=False),
            "delta": nn.Linear(64, w, bias=False),
            "resources": nn.Sequential(nn.RMSNorm(w), nn.Linear(w, 96), nn.SiLU(),
                                       nn.Linear(96, RESOURCE_SIZE)),
            "feedback": nn.Linear(RESOURCE_SIZE, 1, bias=False),
            "skill": nn.Linear(w, 512, bias=False),
        })
        for name in ("score", "delta", "feedback"):
            nn.init.zeros_(self.payment[name].weight)

    def forward(self, *, pay_data=None, pay_keep=None, return_tokens=False,
                return_future=False, use_dynamics=True, **kw):
        if pay_data is None:
            return super().forward(return_tokens=return_tokens, return_future=return_future,
                                   use_dynamics=use_dynamics, **kw)
        ((scores, value, count), tokens, state), future = super().forward(
            return_tokens=True, return_future=True, use_dynamics=use_dynamics, **kw)
        base = pay_data[..., 0].long()
        def select(x):
            return x.gather(1, base[..., None].expand(-1,-1,x.size(-1)))
        net = self.payment
        hidden = F.silu(select(net["context"](tokens)) + net["features"](pay_data[...,2:]/4))
        # Identity rows are preparation choices mixed into a rollout batch.
        active = (pay_data[...,2] >= 0) & pay_keep
        adjusted = select(future) + net["delta"](hidden) * active.unsqueeze(-1)
        bonus = net["score"](hidden) + net["feedback"](net["resources"](adjusted).detach())
        joint = scores.gather(1, base).float() + pay_data[...,1] + bonus.squeeze(-1)*active
        output = (joint.masked_fill(~pay_keep, -torch.inf), value, count)
        result = (output, tokens, state) if return_tokens else output
        return (result, adjusted) if return_future else result


def auxiliary(model, future, chosen, rows, catalog):
    selected = future[torch.arange(len(rows), device=future.device), chosen]
    pred = model.payment["resources"](selected).float()
    labels = [r.get("horizons_v2", {}) for r in rows]
    losses = {}
    for key, start, end in (("resource",0,11), ("settlement",11,11+WIDTH),
                            ("progress",11+WIDTH,RESOURCE_SIZE)):
        ids = [i for i,r in enumerate(labels) if key in r]
        if ids:
            y = pred.new_tensor([labels[i][key] for i in ids])
            valid = y >= 0
            loss = F.smooth_l1_loss(pred[ids,start:end], y, reduction="none", beta=.1)
            losses[key] = (loss*valid).sum()/valid.sum().clamp_min(1)
    # Contrast the actual public skill with other skill texts, never private cards.
    ids = [i for i,r in enumerate(labels) if r.get("skill") and catalog.position(r["skill"])]
    skills = sorted({labels[i]["skill"] for i in ids})
    if len(skills) > 1:
        table = torch.stack([catalog.lookup(s)[:512] for s in skills]).to(pred.device)
        logits = F.normalize(model.payment["skill"](selected[ids]).float()) @ F.normalize(table).T
        target = torch.tensor([skills.index(labels[i]["skill"]) for i in ids],device=pred.device)
        losses["skill"] = F.cross_entropy(logits * 10, target)
    return losses


def migrate(source, dest, policy_class=V31Policy, prefix="payment.", drop=None):
    state = torch.load(source, map_location="cpu", weights_only=True)
    if drop:
        state = {k:v for k,v in state.items() if not k.startswith(drop)}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        model = policy_class()
        expected = {k for k in model.state_dict() if not k.startswith(prefix)}
        if set(state) != expected:
            raise ValueError("expected an unmodified V3 checkpoint")
        model.load_state_dict({**model.state_dict(), **state}, strict=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        torch.save(model.state_dict(), out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    migrate(args.source, args.dest)
