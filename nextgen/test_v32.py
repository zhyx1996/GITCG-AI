import math
import unittest
from unittest.mock import patch

import torch

from bridge import ELEMENTS
from legacy.model import AF
from .payments import generic_options
from .rollout_pool import collate
from .sampling import payment_distribution
from .v3 import V3Policy
from .v31 import add_payments
from .v32 import V32Policy, SUGGESTION


class GeneralPayments(unittest.TestCase):
    def test_options_ignore_collectors_and_auto_payment(self):
        features = {"dice_"+k:int(i<3) for i,k in enumerate(ELEMENTS)}
        moves = [dict(verb="switch",features=dict(any_cost=1,elemental_cost=0,same_cost=0))]
        row = dict(entities=[dict(ref="self",features=features)],legal_actions=moves)
        baseline = generic_options(row)
        row["entities"].append(dict(ref="self/support/0",side="self",kind="support",card_id=322008))
        row["resources"] = [dict(owner="self/support/0",name="collected",value=2)]
        moves[0]["features"]["payment_cryo"] = 1
        with patch("nextgen.payments.recovery",side_effect=AssertionError):
            self.assertEqual(baseline,generic_options(row))
        self.assertEqual(len(baseline),3)
        for _,dice,x,prior in baseline:
            self.assertEqual(len(x),16)
            self.assertEqual(x[dice[0]-1],1)
            self.assertEqual(sum(x[8:]),2)
            self.assertAlmostEqual(prior,-math.log(3))

    def test_top_p_groups_before_filtering(self):
        # The most likely action has three less likely individual payments.
        logits = torch.tensor([[.2,.2,.2,.4,1.]]).log()
        base = torch.tensor([[0,0,0,1,0]])
        legal = torch.tensor([[True,True,True,True,False]])
        mask = torch.tensor([[True,True]])
        out = payment_distribution(logits,legal,base,mask,.55)
        torch.testing.assert_close(out,torch.tensor([[1/3,1/3,1/3,0.,0.]]))
        torch.testing.assert_close(payment_distribution(logits,legal,base,mask,1),
                                   torch.tensor([[.2,.2,.2,.4,0.]]))

    def test_shared_policy_and_mixed_batch(self):
        model = V32Policy().eval()
        self.assertFalse(hasattr(model,"feedback"))
        self.assertFalse(hasattr(model,"payment"))
        plans = [(0,[1],[1,0]+[0]*14,-math.log(2)),(0,[2],[0,1]+[0]*14,-math.log(2)),
                 (1,[],[0]*16,0.)]
        x = dict(act_keep=torch.ones(1,2,dtype=torch.bool))
        add_payments([{"pay31":plans}],x)
        rows = [{k:v[0].numpy() for k,v in x.items()}, {"act_keep":x["act_keep"][0].numpy()}]
        kw = dict(collate(rows),act_num=torch.ones(2,2,len(AF)*2))
        tokens = torch.randn(2,2,384)
        with patch.object(V3Policy,"forward",return_value=((None,None,None),tokens,None)) as parent:
            scores = model(**kw,use_dynamics=False)[0]
            used = parent.call_args.kwargs["act_num"]
            self.assertFalse(used[0,:,SUGGESTION].any())
            self.assertTrue(used[1,:,SUGGESTION].all())
        raw = model.policy(tokens).squeeze(-1)
        torch.testing.assert_close(scores[0,:2].logsumexp(0),raw[0,0])
        torch.testing.assert_close(scores[1,:2],raw[1])
        self.assertTrue(torch.isneginf(scores[1,2]))
        (scores[0,0]-scores[0,1]).backward()
        self.assertGreater(model.dice_projection.weight.grad.norm().item(),0)



class FusionTest(unittest.TestCase):
    def test_relative_correction(self):
        from .v32 import relative_correction
        x = torch.tensor([[.01,.02,100.],[2.,2.,0.]],requires_grad=True)
        mask = torch.tensor([[True,True,False],[True,True,False]])
        y = relative_correction(x,mask)
        self.assertTrue(torch.allclose(y,relative_correction(x+1,mask),atol=1e-6))
        self.assertGreater((y[0,1]-y[0,0]).item(),.03)
        self.assertTrue((y[1]==0).all() and (y[:,2]==0).all())
        self.assertLessEqual(relative_correction(x*1000,mask).abs().max(),.25)
        y[0,0].backward()
        self.assertTrue(x.grad[0,0]>0 and x.grad[0,2]==0)
