import math
import unittest
import torch

from .ppo_bc import action_nll, with_payments
from .audit_v33_policy import action_probs, roll_difference


class MarginalImitation(unittest.TestCase):
    def test_roll_counts_not_order(self):
        from arena.preparation import options
        from bridge import dice_features
        dice = [1,1,3,8]
        actions, replies = zip(*options("roll", dict(dice=dice)))
        row = dict(entities=[dict(ref="self", features=dice_features("dice_", dice))],
                   legal_actions=actions, chosen=replies.index([1,1]))
        result = roll_difference(row, replies.index([1,3]))
        self.assertEqual(result["different_dice"], 2)
        self.assertEqual((result["missing_cryo"],result["extra_pyro"]), (1,1))
        self.assertEqual(result["dice"], 4)

    def test_roll_options_are_not_payments_in_mixed_batches(self):
        from .v31 import add_payments
        roll = dict(phase="roll", legal_actions=[dict(verb="reroll")] * 2)
        prepared = with_payments(roll)
        self.assertNotIn("pay31", prepared)
        x = {}
        add_payments([dict(pay31=[(0, [], [0]*16, 0.)]), prepared], x)
        self.assertEqual(x["pay_data"][1,:,0].tolist(), [0,1])
        self.assertTrue(x["pay_data"][1,:,2:].eq(-1).all())
        self.assertTrue(x["pay_keep"][1].all())
        with self.assertRaises(ValueError):
            with_payments(dict(roll, pay31=[]))

    def test_joint_action_loss_and_gradient(self):
        scores = torch.tensor([[.30,.28,.42],[.10,.90,.1]]).log().requires_grad_()
        plans = torch.tensor([[[0],[0],[1]], [[0],[1],[0]]])
        valid = torch.tensor([[True,True,True],[True,True,False]])
        targets = torch.tensor([0,1])
        loss = action_nll(scores, plans, valid, targets)
        self.assertAlmostEqual(loss.item(), -(math.log(.58)+math.log(.9))/2, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(scores.grad[1,2].item(), 0)
        self.assertTrue((scores.grad[0,:2] < 0).all())
        self.assertGreater(scores.grad[0,2].item(), 0)
        p = action_probs(scores.detach().masked_fill(~valid, -torch.inf), dict(
            pay_data=plans,act_keep=torch.ones(2,2,dtype=torch.bool)))
        torch.testing.assert_close(p, torch.tensor([[.58,.42],[.10,.90]]))

    def test_no_free_credit_from_more_ways_to_pay(self):
        for n in (1,2,8,32):
            logits = torch.tensor([[-math.log(n)] * n + [0.]])
            plan = torch.tensor([[[0]]*n + [[1]]])
            result = action_nll(logits,plan,torch.ones_like(logits,dtype=torch.bool),torch.tensor([0]))
            self.assertAlmostEqual(result.item(), math.log(2), places=6)
