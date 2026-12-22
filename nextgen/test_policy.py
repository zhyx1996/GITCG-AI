import copy
import unittest

import torch
from google.protobuf.json_format import ParseDict
from gitcg import Notification
from baseline.baseline import player_view

from .catalog import Catalog, TEXT
from .features import batch, fixture, from_game, observe, split_games, WINDOW
from .policy import Policy, Config, losses
from .sampling import distribution, choose


class SplitValueTest(unittest.TestCase):
    def test_equivalence_and_gradient_isolation(self):
        model = Policy(Config(width=32, heads=4)).eval()
        inputs = batch(from_game(fixture(1729))[:4], Catalog())
        with torch.no_grad():
            original = model(**inputs)
        model.split_value()
        current = model(**inputs)
        for before, after in zip(original, current):
            torch.testing.assert_close(before, after)
        current[1].sum().backward()
        self.assertIsNotNone(model.encoder.layers[3].linear1.weight.grad)
        self.assertIsNone(model.encoder.layers[4].linear1.weight.grad)
        self.assertIsNotNone(model.critic[0].linear1.weight.grad)


class SamplingTest(unittest.TestCase):
    def test_indexed_cache(self):
        rows = from_game(fixture(1729))[:12]
        catalog = Catalog()
        direct = batch(rows, catalog)
        indexed = batch(rows, catalog, indexed=True)
        for key in ("entity_card","move_card","hist_cards","opp_card"):
            indexed[key] = catalog.features[indexed[key].squeeze(-1).long()]
        for key in direct:
            self.assertTrue(torch.equal(direct[key], indexed[key]), key)

    def test_filters(self):
        p = torch.tensor([[.60, .25, .10, .04, .01, 1.], [.1, .9, 1., 1., 1., 1.]])
        mask = torch.tensor([[1,1,1,1,1,0], [1,1,0,0,0,0]], dtype=torch.bool)
        for args, counts in [({"top_k": 3}, [3, 2]), ({"fraction": .8}, [4, 2]),
                             ({"top_p": .8}, [2, 1]), ({"top_k": 2, "top_p": .6}, [1, 1])]:
            probs = distribution(p.log(), mask, **args)
            self.assertEqual((probs > 0).sum(-1).tolist(), counts)
            self.assertTrue((probs[~mask] == 0).all())
            torch.testing.assert_close(probs.sum(-1), torch.ones(2))
        actual = distribution(p.log(), mask, top_p=.8)
        torch.testing.assert_close(actual[0, :2], p[0, :2] / .85)
        for _ in range(10):
            idx, _ = choose(p.log(), mask, top_p=.8)
            self.assertEqual(idx[1], 1)
            self.assertLess(idx[0], 2)

    def test_invalid_and_single(self):
        mask = torch.tensor([[False, True]])
        s = torch.tensor([[-float("inf"), -300.]])
        self.assertEqual(distribution(s, mask, top_p=.01).tolist(), [[0, 1]])
        for arg in (dict(top_k=0), dict(top_p=0), dict(fraction=1.1), dict(temperature=-1)):
            with self.assertRaises(ValueError):
                distribution(s, mask, **arg)
        with self.assertRaises(ValueError):
            distribution(s, ~mask & mask)


class NextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        cls.catalog = Catalog()
        cls.game = fixture(1729)
        cls.rows = from_game(cls.game)
        cls.steps = [s for s in cls.game["trace"] if s["kind"] == "action"]
        cls.model = Policy(Config(width=32, layers=1, heads=4)).eval()

    def test_partial_public_history(self):
        from .history import ENEMY, PLAY, opponent_tokens
        play = [1, ENEMY, PLAY, 332004]
        base = dict(self.rows[3], provenance={"public_history": [play]})
        missing = dict(base, public_history=None)
        empty = dict(base, public_history=[])
        unknown = dict(base, public_history=[[1, ENEMY, PLAY, None]])
        gap = [1, ENEMY, "gap", None]
        partial = dict(base, public_history=[play, gap, gap, play])
        self.same_inputs(missing, self.rows[3])
        self.same_inputs(unknown, dict(unknown, provenance={}))
        self.same_inputs(partial, dict(base, public_history=[play, gap, play]))
        self.assertEqual(opponent_tokens(partial)[2], ("gap", None))
        self.assertEqual(len(opponent_tokens(partial)), 4)
        inputs = batch([base, missing, empty, unknown, partial], self.catalog)
        self.assertEqual(len(set(inputs["opp_kind"][:, 0].tolist())), 3)
        self.assertFalse(inputs["opp_card"][1:4].any())
        self.assertTrue(inputs["opp_card"][0].any())
        logits = self.model(**inputs)[0]
        self.assertTrue(torch.isfinite(logits[inputs["act_keep"]]).all())
        grad, = torch.autograd.grad(logits[inputs["act_keep"]].sum(), self.model.opponent.weight)
        self.assertGreater(grad.abs().sum().item(), 0)

    def same_inputs(self, a, b):
        x, y = batch([a], self.catalog), batch([b], self.catalog)
        for key in x:
            self.assertTrue(torch.equal(x[key], y[key]), key)

    def test_private_zones_never_affect_tensorization(self):
        for seat in (0, 1):
            step = next(s for s in self.steps if s["seat"] == seat)
            obs = copy.deepcopy(step["observation"])
            opponent = obs["player"][1-seat]
            n, m = opponent.pop("hand_count"), opponent.pop("dice_count")
            for p in obs["player"]:
                p.pop("pile_count")
            samples = []
            for secret in (1, 7):
                opponent["hand_card"] = [dict(id=-100-j, definition_id=123000+secret) for j in range(n)]
                opponent["dice"] = [secret]*m
                opponent["initiative_skill"] = [dict(definition_id=secret)]
                for p in obs["player"]:
                    p["pile_card"] = [dict(id=-200, definition_id=secret)]
                view = player_view(ParseDict(obs, Notification().state), seat)
                samples.append(observe(seat, view, step["candidates"], []))
            self.same_inputs(*samples)
            view["player"][1-seat]["dice"] = [1]
            with self.assertRaises(ValueError):
                observe(seat, view, step["candidates"], [])

    def test_causal_per_seat_history(self):
        past = [[], []]
        for s, r in zip(self.steps, self.rows, strict=True):
            k = s["seat"]
            self.assertEqual([e["verb"] for e in r["history"]], past[k][-WINDOW:])
            past[k].append(r["legal_actions"][r["chosen"]]["verb"])
        changed = copy.deepcopy(self.game)
        # Change only seat 1's demonstration. No previous or future seat 0 inputs may change.
        s = next(x for x in changed["trace"] if x["kind"] == "action" and x["seat"] == 1)
        s["chosen"] = len(s["candidates"])-1
        alt = s["candidates"][-1]
        s.update(chosen_engine_index=alt["engine_index"], used_dice=alt["action"].get("auto_selected_dice", []))
        for old, new, step in zip(self.rows, from_game(changed), self.steps, strict=True):
            if step["seat"] == 0:
                self.assertEqual(old, new)

    def test_future_labels_not_inputs(self):
        row = self.rows[3]
        self.same_inputs(row, dict(row, outcome=.5, chosen=1, next_public_count=8, imitation_weight=0))
        isolated = dict(row, imitation_weight=0)
        isolated.pop("next_public_count", None)
        result = losses(self.model(**batch([isolated], self.catalog)), [isolated])
        self.assertEqual(result["imitation"].item(), 0.)
        self.assertEqual(result["auxiliary"].item(), 0.)
        torch.testing.assert_close(result["total"], result["value"]*.5)

    def test_special_resources(self):
        from .features import visible_resources
        obs = {"player": [{"character": [{"special_energy_name": "fightingSpirit",
                                          "energy": 5, "max_energy": 3}]},
                          {"character": [{"special_energy_name": "serpentsSubtlety",
                                          "energy": 4, "max_energy": 7}]}]}
        for seat, skill, cap, threshold, spent in [(0, 13153, 6, 3, 5), (1, 11163, 7, 2, 4)]:
            row = copy.deepcopy(self.rows[0])
            row["resources"] = visible_resources(obs, seat)
            own, other = row["resources"]
            self.assertEqual(other["owner"], "opponent/character/0")
            self.assertEqual((own["cap"], own["threshold"]), (cap, threshold))
            action = row["legal_actions"][0]
            action.update(source=own["owner"], action_id=f"skill/{skill}", verb="use_skill")
            before = batch([row], self.catalog)
            action["special_energy_cost"] = threshold
            after = batch([row], self.catalog)
            self.assertEqual(after["act_resource"][0, 0, -4:].tolist(), [threshold, spent, 1, 1])
            self.assertFalse(torch.equal(self.model(**before)[0], self.model(**after)[0]))
        obs["player"][0]["character"] = [{"special_energy_name": "future"}]
        unknown = visible_resources(obs, 0)[0]
        self.assertEqual(unknown["value"], 0)
        self.assertNotIn("cap", unknown)

    def test_variable_resources(self):
        row = self.rows[0]
        owner = next(e["ref"] for e in row["entities"] if e["kind"] == "character")
        r = dict(row, resources=[dict(owner=owner, name="future_counter", value=3, cap=7)])
        s = dict(row, resources=[dict(owner=owner, name="future_counter", value=5, cap=7)])
        scores = self.model(**batch([r, s], self.catalog))[0]
        self.assertFalse(torch.allclose(scores[0], scores[1]))
        with self.assertRaises(ValueError):
            batch([dict(r, resources=[dict(owner="opponent/hand_card/0", name="x")])], self.catalog)

    def test_no_id_lookup_weights_or_missing_fixture_text(self):
        c = Catalog()
        for n in (1729, 1730):
            rows = from_game(fixture(n))
            for start in range(0, len(rows), 16):
                x = batch(rows[start:start+16], c)
                self.assertFalse(x["enc"][..., 3].any())
                self.assertFalse(x["act"][..., 4].any())
        self.assertFalse(c.missing)
        self.assertAlmostEqual(c.lookup(332004)[:TEXT].norm().item(), 1., places=5)
        self.assertFalse(c.features.requires_grad)
        with self.assertRaises(ValueError):
            split_games([self.game, fixture(1730)], {321002})

    def test_ordered_targets_and_legal_set_permutation(self):
        r = copy.deepcopy(self.rows[0])
        targets = [e["ref"] for e in r["entities"] if e["kind"] == "character"]
        r["legal_actions"][0]["extra_targets"] = targets[:2]
        s = copy.deepcopy(r)
        s["legal_actions"][0]["extra_targets"].reverse()
        reverse = dict(r, legal_actions=list(reversed(r["legal_actions"])))
        x = batch([r, s, reverse], self.catalog)
        scores, _, _ = self.model(**x)
        self.assertNotEqual(scores[0, 0].item(), scores[1, 0].item())
        torch.testing.assert_close(scores[0], scores[2].flip(0), atol=2e-6, rtol=1e-5)

    def test_padding_invariance(self):
        short = min(self.rows, key=lambda r: len(r["legal_actions"]))
        long = max(self.rows, key=lambda r: len(r["legal_actions"]))
        a = self.model(**batch([short], self.catalog))
        b = self.model(**batch([short, long], self.catalog))
        for before, after in zip(a, b):
            torch.testing.assert_close(before.flatten(), after[0].flatten()[:before.numel()],
                                       atol=3e-6, rtol=1e-5)
        self.assertTrue(torch.isneginf(b[0][0, a[0].size(1):]).all())
