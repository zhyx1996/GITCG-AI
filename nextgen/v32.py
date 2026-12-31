"""V3.2: share the V3 policy and forecasting heads across legal payments."""
import argparse
from pathlib import Path

import torch
from torch import nn
from bridge import ELEMENTS
from legacy.model import AF
from .policy import gather
from .v3 import V3Policy
from .v31 import migrate

DICE = tuple(AF.index("payment_"+face) for face in ELEMENTS)
SUGGESTION = DICE + tuple(i+len(AF) for i in DICE)


def relative_correction(delta, keep):
    """Experimental: amplify small candidate differences, bound large ones."""
    valid = delta.float().masked_fill(~keep, 0.)
    center = valid.sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp_min(1)
    return (.25 * torch.tanh(16 * (valid - center))).masked_fill(~keep, 0.)


class V32Policy(V3Policy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The old PreviewHead is not trained or invoked in this version.
        del self.feedback
        self.dice_projection = nn.Linear(16, 2*self.cfg.width, bias=False)
        nn.init.zeros_(self.dice_projection.weight)

    def forward(self, *, pay_data=None, pay_keep=None, return_tokens=False,
                return_future=False, use_dynamics=True, relative_fusion=False, **kw):
        if relative_fusion and (pay_data is None or not use_dynamics):
            raise ValueError("relative fusion requires joint V3.2 candidates and dynamics")
        if pay_data is None:
            return super().forward(return_tokens=return_tokens, return_future=return_future,
                                   use_dynamics=use_dynamics, **kw)
        if pay_data.size(-1) != 18:
            raise ValueError("V3.2 expects only paid and remaining dice")
        if return_future and not use_dynamics:
            raise ValueError("future predictions require dynamics")

        # Ignore the engine's default payment. Keep reroll features in mixed batches.
        joint = pay_data[...,2].ge(0) & pay_keep
        numbers = kw["act_num"].clone()
        numbers[...,SUGGESTION] = numbers[...,SUGGESTION].masked_fill(
            joint.any(1)[:,None,None], 0.)
        kw["act_num"] = numbers
        (_, value, count), actions, state = super().forward(
            return_tokens=True, use_dynamics=False, **kw)
        base = pay_data[...,0].long()
        payment = pay_data[...,2:].masked_fill(~joint[...,None],0.)
        move_delta, state_delta = self.dice_projection(payment/8).chunk(2,dim=-1)
        moves = gather(actions, base) + move_delta
        scores = self.policy(moves).squeeze(-1)
        if use_dynamics:
            keep = torch.cat((kw["enc_keep"], kw["res_owner"].ne(0), kw["ledger_keep"]),1)
            future, _ = self.dynamics(actions, state, keep)
            future = gather(future,base) + state_delta
            delta = self.dynamics.correction(moves, future, value, state)
            scores = scores + (relative_correction(delta, pay_keep) if relative_fusion else delta)
        # -log(number of payments) avoids giving an action extra mass by duplication.
        result = ((scores.float()+pay_data[...,1]).masked_fill(~pay_keep,-torch.inf),value,count)
        if return_tokens:
            result = result, moves, state
        return (result,future) if return_future else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    migrate(args.source, args.dest, V32Policy, "dice_projection.", drop="feedback.")
