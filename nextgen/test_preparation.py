import unittest

import torch

from arena.preparation import options
from legacy.model import KINDS, SIDES
from nextgen.v3 import DeckToken


class PreparationTest(unittest.TestCase):
    def test_hand_and_active(self):
        own = dict(hand_card=[dict(id=i) for i in range(5)],
                   character=[dict(id=i) for i in (12, 13, 14)])
        hands = list(options("mulligan", own))
        self.assertEqual(len(set(tuple(ids) for _, ids in hands)), 32)
        self.assertEqual(hands[0][1], [])
        self.assertEqual(hands[-1][0]["extra_targets"][-1], "self/hand_card/4")
        for phase in ("choose_active", "forced_switch"):
            self.assertEqual([c for _, c in options(phase, own, [14, 12])], [12, 14])

    def test_reroll_multisets(self):
        choices = list(options("roll", {"dice": [1, 2, 1]}))
        self.assertEqual(len(choices), 6)
        self.assertEqual({tuple(x) for _, x in choices},
                         {(), (1,), (1, 1), (2,), (1, 2), (1, 1, 2)})
        self.assertEqual(len({tuple(sorted(a["features"].items())) for a, _ in choices}), 6)

    def test_choices(self):
        import gitcg
        req = gitcg.SelectOptionRequest(prompt="请选择")
        req.options.add(text="抽一张牌")
        req.options.add(text="治疗出战角色")
        opts = list(options("select_option", {}, req))
        self.assertEqual([v for _,v in opts], [0,1])
        self.assertIn("治疗", opts[1][0]["option_text"])
        self.assertEqual(list(options("select_card", {}, [312001,312002]))[1],
                         (dict(verb="choose_option", action_id="card/312002", features={}),312002))

    def test_element_roll(self):
        from types import SimpleNamespace as NS
        from agents.openshen import OpenShen
        player = NS(character=[NS(definition_id=1101, defeated=False),
                               NS(definition_id=1201, defeated=True),
                               NS(definition_id=1301, defeated=False)], dice=[1,2,3,4,4,8])
        self.assertEqual(OpenShen.reroll(player), [2,4,4])

    def test_pool(self):
        layer = DeckToken(1)
        with torch.no_grad():
            for p in layer.attention.parameters():
                p.zero_()
            layer.project.weight.fill_(1)
        kind = torch.full((1, 2), KINDS.index("character")+1)
        side = torch.tensor([[SIDES.index("self")+1, SIDES.index("opponent")+1]])
        flags = torch.tensor([[0, 0, 1]])
        args = (torch.tensor([[[3.], [99.]]]), torch.tensor([[[1.], [4.], [99.]]]),
                kind, side, kind.bool(), torch.tensor([[[0, 2], [0, 1], [1, 1]]]),
                torch.ones(1, 3, dtype=torch.bool), flags)
        self.assertAlmostEqual(layer(*args).item(), 5.)
        flags[:, 2] = 0
        self.assertAlmostEqual(layer(*args).item(), 3.)
