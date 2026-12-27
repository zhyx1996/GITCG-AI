import copy
import json
import unittest

import torch

from bridge import convert, encode_view, response_for
from .policy import Config, EntityPolicy, collect_vocab, collate
from .smoke import SOURCE


def encode(step):
    return encode_view(step["seat"], step["observation"], step["candidates"])


class TestBridge(unittest.TestCase):
    def test_special_energy_payment(self):
        from bridge import costs, check_payment, dice_cost
        fee = costs([dict(type=3, count=4), dict(type=11, count=3)])
        self.assertEqual((dice_cost(fee), fee[11]), (4, 3))
        check_payment(fee, [3]*4, [3]*4)
        with self.assertRaises(ValueError):
            check_payment(fee, [], [3]*4)
        with self.assertRaises(ValueError):
            costs([dict(type=12, count=1)])

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.games = [json.loads(p.read_bytes()) for p in sorted(SOURCE.glob("seed-*.json"))]
        cls.steps = [s for g in cls.games for s in g["trace"] if s["kind"] == "action"]
        cls.train, cls.hold = map(convert, cls.games)
        cls.rows = cls.train + cls.hold
        cls.vocab = collect_vocab(cls.train)

    def test_engine_upgrade(self):
        game = dict(self.games[0], package="0.23.0", engine="0.23.0")
        self.assertEqual(len(convert(game)), len(self.train))
        with self.assertRaises(ValueError):
            convert(dict(game, engine="0.22.1"))

    def test_all_candidates_and_labels(self):
        self.assertEqual((len(self.train), len(self.hold)), (103, 118))
        self.assertEqual(sum(len(r["legal_actions"]) for r in self.rows), 2857)
        for s, r in zip(self.steps, self.rows, strict=True):
            actions = r["legal_actions"]
            self.assertEqual(len(actions), len(s["candidates"]))
            self.assertEqual(len(actions), len({json.dumps(a, sort_keys=True) for a in actions}))
            self.assertEqual(r["outcome"], float(s["seat"] == 1))
            for j, raw in enumerate(s["candidates"]):
                reply = response_for(s["candidates"], j)
                self.assertEqual(reply["chosen_action_index"], raw["engine_index"])
                self.assertEqual(reply["used_dice"], raw["action"].get("auto_selected_dice", []))
            answer = response_for(s["candidates"], r["chosen"])
            self.assertEqual(answer["chosen_action_index"], s["chosen_engine_index"])
            self.assertEqual(answer["used_dice"], s["used_dice"])

    def test_view_allowlist_both_seats(self):
        for s, row in zip(self.steps, self.rows, strict=True):
            self.assertEqual(set(row), {"global", "entities", "legal_actions", "phase", "outcome", "chosen"})
            other = s["observation"]["player"][1-s["seat"]]
            for e in row["entities"]:
                if e["side"] != "opponent":
                    continue
                self.assertNotIn(e["kind"], ("hand_card", "visible_choice"))
                if e["kind"] == "team":
                    for name in ("hand_count", "dice_count"):
                        self.assertEqual(e["features"][name], other[name])
                for key in e["features"]:
                    self.assertFalse(key.startswith("dice_") and key != "dice_count")
                self.assertNotIn("id", e)

    def test_private_fields_and_preview_rejected(self):
        for seat in (0, 1):
            step = next(s for s in self.steps if s["seat"] == seat)
            for field in ("hand_card", "dice", "initiative_skill", "pile_card"):
                sample = copy.deepcopy(step)
                sample["observation"]["player"][1-seat][field] = [123456]
                with self.assertRaises(ValueError):
                    encode(sample)
            sample = copy.deepcopy(step)
            sample["observation"]["player"][seat]["pile_card"] = []
            with self.assertRaises(ValueError):
                encode(sample)
            sample = copy.deepcopy(step)
            sample["candidates"][0]["action"]["preview"] = [{"hidden": 123456}]
            with self.assertRaises(ValueError):
                encode(sample)

    def test_hidden_content_cannot_change_model_input(self):
        from baseline.baseline import player_view
        from gitcg import Notification
        from google.protobuf.json_format import ParseDict
        for seat in (0, 1):
            step = next(s for s in self.steps if s["seat"] == seat)
            obs = copy.deepcopy(step["observation"])
            for p in obs["player"]:
                p.pop("pile_count")
            other = obs["player"][1-seat]
            n, m = other.pop("hand_count"), other.pop("dice_count")
            views = []
            for secret in (1, 7):
                other["hand_card"] = [dict(id=-9000-i, definition_id=900000+secret) for i in range(n)]
                other["dice"] = [secret] * m
                other["initiative_skill"] = [dict(definition_id=secret)]
                for p in obs["player"]:
                    p["pile_card"] = [dict(id=-8000, definition_id=secret)]
                state = ParseDict(obs, Notification().state)
                views.append(encode_view(seat, player_view(state, seat), step["candidates"]))
            self.assertEqual(views[0], views[1])
            left, right = [collate([v], self.vocab) for v in views]
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]))

    def test_labels_and_metadata_are_not_features(self):
        g = copy.deepcopy(self.games[0])
        g.update(winner=0, seed=-42, decks=[{"forbidden": 456789}])
        altered = convert(g)
        self.assertNotEqual(self.train[0]["outcome"], altered[0]["outcome"])
        altered[0]["chosen"] = 1
        left, right = collate(self.train, self.vocab), collate(altered, self.vocab)
        for key in left:
            self.assertTrue(torch.equal(left[key], right[key]))

    def test_holdout_unknowns_and_known_zeros(self):
        from legacy.model import EF
        self.assertNotIn("card:115104", self.vocab)
        self.assertNotIn("action:skill/22033", self.vocab)
        batch = collate(self.hold, self.vocab)
        self.assertTrue((batch["enc"][..., 3] == 1).any())
        self.assertTrue((batch["act"][..., 4] == 1).any())
        first = collate(self.train[:1], self.vocab)
        # All own dice colors known, including zeros. Opponent colors unknown.
        for j, e in enumerate(self.train[0]["entities"], 1):
            if e["kind"] == "team":
                for name in EF:
                    if name.startswith("dice_") and name != "dice_count":
                        known = first["enc_num"][0, j, len(EF) + EF.index(name)]
                        self.assertEqual(known.item(), float(e["side"] == "self"))

    def test_bad_actions_and_perspective_rejected(self):
        for key, value in (("validity", 3), ("auto_selected_dice", [8]*3),
                           ("auto_selected_dice", [3, 3, 6]),
                           ("use_skill", dict(skill_definition_id=14111, target_ids=[9999999]))):
            step = copy.deepcopy(self.steps[0])
            step["candidates"][0]["action"][key] = value
            with self.assertRaises(ValueError):
                encode(step)
        step = copy.deepcopy(self.steps[0])
        step["seat"] = 1-step["seat"]
        with self.assertRaises(ValueError):
            encode(step)
        for key, value in (("chosen", -1), ("chosen_engine_index", 456789), ("used_dice", [])):
            bad = dict(self.games[0], trace=[dict(self.steps[0], **{key: value})], action_count=1)
            with self.assertRaises(ValueError):
                convert(bad)

    def test_payment_multisets(self):
        step = copy.deepcopy(self.steps[0])
        original = encode(step)["legal_actions"][0]
        step["candidates"][0]["action"]["auto_selected_dice"] = [4, 3, 6]
        alternate = encode(step)["legal_actions"][0]
        self.assertNotEqual(original, alternate)
        self.assertEqual((original["features"]["payment_hydro"], alternate["features"]["payment_pyro"]), (1, 1))

    def test_ordered_multi_target_and_padding(self):
        step = copy.deepcopy(self.steps[0])
        card = step["candidates"][1]["action"]["play_card"]
        ids = [c["id"] for c in step["observation"]["player"][step["seat"]]["character"]]
        card["target_ids"] = ids
        left = encode(step)
        card["target_ids"] = [ids[0], ids[2], ids[1]]
        right = encode(step)
        self.assertNotEqual(left["legal_actions"][1], right["legal_actions"][1])
        batch = collate([left, right, self.rows[-1]], self.vocab)
        self.assertFalse(torch.equal(batch["extra_targets"][0, 1], batch["extra_targets"][1, 1]))
        torch.manual_seed(11)
        policy = EntityPolicy(Config(len(self.vocab)+2, width=32, layers=1))
        scores, _ = policy(**batch)
        self.assertNotEqual(scores[0, 1].item(), scores[1, 1].item())
        self.assertTrue(torch.isneginf(scores[~batch["act_keep"]]).all())
        scores[batch["act_keep"]].sum().backward()
        self.assertTrue(torch.isfinite(policy.policy[0].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
