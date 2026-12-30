import unittest

import torch

from agents.adapters import DATA, DECKS, EXPERT_DECKS
from .offline import actor_parameters, advantage_weights, eligible, split
from .policy import Policy
from .local_data import schedule
from .expert_bc import expert_rows


class OfflineTest(unittest.TestCase):
    def test_expert_cloning_excludes_other_agents_and_forced_moves(self):
        record = dict(teacher_agent="expert", teacher_method="deck/skill",
                      legal_actions=[{}, {}], outcome=0)
        rows = [record, dict(record, teacher_agent="llm"),
                dict(record, teacher_agent="dstcg"), dict(record, teacher_agent="rule"),
                dict(record, teacher_method="fallback/skill"), dict(record, legal_actions=[{}])]
        self.assertEqual(expert_rows(rows), [record])

    def test_expert_rotation(self):
        games = list(schedule(91240, 24, [], True))
        self.assertEqual(len(games), 48)
        self.assertEqual({g[2][0]["id"] for g in games[::2]}, set(EXPERT_DECKS))
        for _, agents, decks, _ in games:
            for agent, deck in zip(agents, decks, strict=True):
                if agent == "expert":
                    self.assertIn(deck["id"], EXPERT_DECKS)
        for first, second in zip(games[::2], games[1::2]):
            self.assertEqual(first[1][0], "expert")
            self.assertEqual(first[1], second[1][::-1])
            self.assertEqual(first[2], second[2][::-1])
            self.assertEqual(first[3], second[3])
        self.assertEqual(sum(first == second for _, _, (first, second), _ in games), 12)

    def test_expert_decks_match_pinned_worker(self):
        if not (DATA/"deck.js").is_file():
            self.skipTest("local expert scripts not installed")
        source = (DATA/"deck.js").read_text("utf8").split("// @module common-host")[0]
        self.assertEqual({k for k in DECKS if 'case "' + k + '": {' in source}, set(EXPERT_DECKS))

    def test_actor_layers(self):
        model = Policy().eval().requires_grad_(False)
        actor_parameters(model, True)
        names = {key for key, param in model.named_parameters() if param.requires_grad}
        self.assertEqual(names, {key for key, _ in model.named_parameters() if
                                 key.startswith(("encoder.layers.4.", "encoder.layers.5.", "policy."))})
        for actor, critic in zip(model.encoder.layers[-2:].parameters(), model.critic.parameters()):
            self.assertTrue(torch.equal(actor, critic))
            self.assertNotEqual(actor.data_ptr(), critic.data_ptr())

    def test_seat_swap_stays_together(self):
        for index in range(100):
            pair = ["raiden", str(index)]
            self.assertEqual(split(pair), split(pair[::-1]))

    def test_policy_sources(self):
        self.assertTrue(eligible("expert", "deck/skill"))
        self.assertTrue(eligible("llm", "teacher"))
        for agent, method in (("expert", "fallback/probe"), ("llm", "forced"),
                              ("dstcg", "model"), ("rule", "rule"), (None, "")):
            self.assertFalse(eligible(agent, method))

    def test_advantage(self):
        weights = advantage_weights(torch.tensor([0., .5, 1., 1., 1.]),
                                    torch.tensor([.5, .5, .5, .8, 0.]))
        self.assertLess(weights[0], 1.)
        self.assertEqual(weights[1], 1.)
        self.assertGreater(weights[2], weights[3])
        self.assertGreater(weights[3], 1.)
        self.assertEqual(weights[4], 8.)
