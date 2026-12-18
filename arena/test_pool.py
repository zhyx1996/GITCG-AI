import json
import random
import unittest

import torch

from arena.import_decks import decode, validate
from arena.pool import DeckPool, OpponentPool, DATA
from bridge import encode_view
from nextgen.features import fixture


class PoolTest(unittest.TestCase):
    def test_inventory(self):
        report = json.loads((DATA.parent / "import.json").read_bytes())
        rows = [json.loads(line) for line in DATA.read_bytes().splitlines()]
        self.assertEqual(len(rows), report["counts"]["unique_decks"])
        self.assertEqual(sum(len(r["refs"]) for r in rows) + sum(report["rejected"].values()),
                         report["counts"]["deck_records"])
        self.assertEqual(len({(tuple(r["characters"]), tuple(r["cards"])) for r in rows}), len(rows))
        for r in rows:
            self.assertEqual(len(set(r["characters"])), 3)
            self.assertEqual(len(r["cards"]), 30)

    def test_holdout_and_sample(self):
        pool = DeckPool(exclude={332004})
        self.assertTrue(all(332004 not in d["cards"] for team in pool.teams.values() for d in team))
        a, b = pool.pair(random.Random(3))
        self.assertNotEqual(set(a["characters"]), set(b["characters"]))
        self.assertEqual([a, b], pool.pair(random.Random(3)))
        with self.assertRaises(ValueError):
            DeckPool(latest_only="7.2")

    def test_snapshot_isolation_and_expiry(self):
        policy = torch.nn.Linear(2, 1)
        pool = OpponentPool(2, (0, 1, 0))
        rng = random.Random(3)
        self.assertEqual(pool.draw(policy, rng)[0], "current")
        pool.add(1, policy)
        with torch.no_grad():
            policy.weight.add_(2.)
        label, model = pool.draw(policy, rng)
        self.assertEqual(label, "history/1")
        self.assertFalse(model.training or model.weight.requires_grad)
        self.assertFalse(torch.equal(model.weight, policy.weight))
        pool.add(2, policy)
        pool.add(3, policy)
        self.assertEqual([k for k, _ in pool.history], [2, 3])
        with self.assertRaises(ValueError):
            pool.add(2, policy)
        self.assertEqual(OpponentPool(weights=(0, 0, 1)).draw(policy, rng), ("rule", None))

    def test_legend_guard(self):
        s = next(s for s in fixture(1729)["trace"] if s["kind"] == "action")
        obs = s["observation"]
        card = obs["player"][s["seat"]]["hand_card"][0]
        card["definition_id"] = 330005
        cost = [dict(type=10, count=1)]
        raw = dict(play_card=dict(card_id=card["id"], card_definition_id=330005), required_cost=cost)
        candidates = [dict(engine_index=12, action=raw)]
        with self.assertRaises(ValueError):
            encode_view(s["seat"], obs, candidates, allow_legend=True)
        card["definition_cost"] = cost
        with self.assertRaises(ValueError):
            encode_view(s["seat"], obs, candidates)
        row = encode_view(s["seat"], obs, candidates, allow_legend=True)
        self.assertEqual(row["legal_actions"][0]["features"]["dice_cost"], 0)

    def test_reject_deck_errors(self):
        with self.assertRaises(ValueError):
            decode("AAAA", {})
        roster = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "order_mismatch"):
            validate(roster, roster[::-1], {}, set())
        rules = dict(characters={str(i): dict(tags=[]) for i in roster},
                     actionCards={"4": dict(tags=[])})
        with self.assertRaisesRegex(ValueError, "copy_limit"):
            validate(roster + [4]*30, roster, rules, {1,2,3,4})
