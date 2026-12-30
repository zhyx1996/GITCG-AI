import math
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from bridge import ELEMENTS
from .advice_policy import joint_row, score_actions
from .bgi_advisor import describe
from .gcg_candidates import payment
from nextgen.payments import generic_options


def fixture():
    stock = ["dendro", "geo", "omni"]
    team = dict(dice_count=len(stock), **{"dice_"+k:stock.count(k) for k in ELEMENTS})
    moves = [dict(verb="tune", source="self/hand_card/0", element="hydro",
                  features=payment([dict(key=10,value=1)], [face], 0)[0])
             for face in ("geo", "dendro")]
    moves.append(dict(verb="end_round", features=payment([], stock, 0)[0]))
    return dict(phase="action", entities=[dict(ref="self",features=team)], legal_actions=moves)


class AdvicePolicyTest(unittest.TestCase):
    def test_multisets_match_native_payment_order_and_leave_original_alone(self):
        row = fixture()
        before = deepcopy(row)
        view = joint_row(row)
        self.assertEqual(row, before)
        self.assertEqual(len(view["legal_actions"]), 2)
        self.assertEqual(view["pay31"], generic_options(view))
        self.assertEqual([p[1] for p in view["pay31"]], [[7],[6],[]])
        self.assertEqual(view["pay31"][0][2][8:], [0,1,0,0,0,1,0,1])

    def test_sum_payments_then_choose_conditional_mode(self):
        row = fixture()
        policy = Mock()
        policy.batch_inputs.return_value = {}
        policy.return_value = (torch.log(torch.tensor([[.35,.25,.40]])), torch.tensor([.1]))
        engine = SimpleNamespace(policy=policy, payment_version=32, catalog=None, device="cpu")
        actions, scores, _ = score_actions(row, engine)
        torch.testing.assert_close(scores.exp(),torch.tensor([.6,.4]))
        self.assertEqual(actions[0]["features"]["payment_dendro"],1)
        self.assertEqual(actions[0]["features"]["payment_geo"],0)
        self.assertEqual(row["legal_actions"][0]["features"]["payment_geo"],1)

    def test_no_duplicate_bonus_or_new_unobserved_tune(self):
        row = fixture()
        row["legal_actions"][1] = deepcopy(row["legal_actions"][0])
        view = joint_row(row)
        self.assertEqual([p[1] for p in view["pay31"]],[[6],[]])
        self.assertTrue(all(math.exp(p[-1])==1 for p in view["pay31"]))

    def test_same_card_in_two_slots_remains_two_choices(self):
        row = fixture()
        row["legal_actions"][1]["source"] = "self/hand_card/1"
        self.assertEqual(len(joint_row(row)["legal_actions"]),3)

    def test_replay_displays_actual_payment(self):
        row = fixture()
        action = row["legal_actions"][0]
        self.assertIn("1岩", describe(action, row, {}))
        self.assertIn("1草", describe(action, row, {},used_dice=[7]))
        self.assertNotIn("1岩", describe(action, row, {},used_dice=[]))
