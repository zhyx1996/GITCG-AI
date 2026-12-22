"""CPU-only checks. No optimizer steps or checkpoint writes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from arena.match import match, DECKS
from .catalog import Catalog
from .features import batch
from .policy import Config, Policy
from .preview import PreviewHead, label, supervised


class PreviewTest(unittest.TestCase):
    def test_mutations(self):
        chars = [dict(id=i, energy=2) for i in range(1, 7)]
        self.assertIsNone(label([], chars))
        self.assertIsNone(label([dict(preview_hint={})], chars))
        events = [
            dict(damage=dict(target_id=4, old_health=2, value=6, reaction_type=2)),
            dict(modify_entity_var=dict(entity_id=4, variable_name="health")),
            dict(modify_entity_var=dict(entity_id=4, variable_name="alive")),
            dict(modify_entity_var=dict(entity_id=1, variable_name="energy")),
            dict(damage=dict(target_id=1, old_health=7, new_health=9)),
            dict(switch_active=dict(character_id=2)),
            dict(move_entity=dict(entity=dict(definition_id=999))),
        ]
        y = label(events, chars)
        self.assertEqual(y[3], [2, 0, 0, 1, 0, 1, 0])
        self.assertEqual(y[0], [0, 2, -2, 0, 0, 0, 0])
        self.assertEqual(y[1][-1], 1)
        self.assertEqual(sum(map(sum, y)), 5)

    def test_same_game_and_gradient(self):
        with TemporaryDirectory() as root:
            def play(enabled):
                return match(["rule", "rule"], [DECKS["bench"], DECKS["mozailu"]],
                             42, Path(root) / str(enabled), headless=True,
                             no_shuffle=True, preview_labels=enabled)
            report, rows = play(True)
            plain, old = play(False)
        self.assertEqual(report, plain)
        self.assertEqual({r["provenance"]["seat"] for r in rows}, {0, 1})
        for r, before in zip(rows, old, strict=True):
            self.assertEqual(len(r["preview_v1"]), len(r["legal_actions"]))
            self.assertEqual({k:v for k,v in r.items() if k != "preview_v1"}, before)
        rows = rows[:6]
        catalog = Catalog()
        x = batch(rows, catalog)
        torch.testing.assert_close(x, batch(old[:6], catalog))
        p = Policy(Config(width=32, heads=4, layers=3)).eval()
        p.split_value()
        h = PreviewHead(32)
        _, missing, count = supervised(p, h, x, old[:6])
        self.assertEqual((missing.item(), count), (0, 0))
        rows[0].pop("preview_v1")
        outputs, loss, n = supervised(p, h, x, rows)
        self.assertGreater(n, 0)
        self.assertEqual(n, sum(t is not None for r in rows[1:] for t in r["preview_v1"]))
        torch.testing.assert_close(outputs, p(**x))
        loss.backward()
        for w in (p.encoder.layers[0].linear1.weight, h.output[-1].weight):
            self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(w.grad.norm().item(), 0)
        self.assertIsNone(p.critic[0].linear1.weight.grad)
        self.assertIsNone(p.policy[-1].weight.grad)
