import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from arena.match import DECKS, match
from .catalog import Catalog
from .ledger_policy import LedgerPolicy
from .policy import Config
from .v3 import V3Policy, supervised_step, transitions


def sample():
    with TemporaryDirectory() as folder:
        _, rows = match(['rule','rule'], [DECKS['raiden'], DECKS['iansan']], 53,
                        Path(folder)/'game', headless=True, no_shuffle=True, preview_labels=True)
    return rows


class DynamicsTest(unittest.TestCase):
    def test_transfer(self):
        cfg = Config(width=32, heads=4, layers=1)
        teacher = LedgerPolicy(cfg).eval()
        state = teacher.state_dict()
        model = V3Policy.from_v2(state, cfg=cfg)
        with self.assertRaises(RuntimeError):
            V3Policy.from_v2({}, cfg=cfg)
        rows = sample()
        pairs = transitions(rows)
        self.assertEqual(len(pairs), len(rows)-2)
        for a, b in pairs:
            self.assertEqual(a['provenance']['seat'], b['provenance']['seat'])
        with self.assertRaises(ValueError):
            transitions(rows[:2]+rows[3:])
        catalog = Catalog()
        outputs, loss, aux, labels, copy = supervised_step(model, teacher, pairs[:8], catalog)
        x = model.batch_inputs([a for a, b in pairs[:8]], catalog)
        torch.testing.assert_close(outputs, teacher(**x, use_feedback=False), atol=0, rtol=0)
        self.assertTrue(torch.isneginf(outputs[0][~x['act_keep']]).all())
        self.assertGreater(labels, 0)
        self.assertTrue(torch.isfinite(copy))
        with unittest.mock.patch.object(model.feedback.head, "forward", side_effect=AssertionError):
            model(**x)
        (loss + aux + outputs[0][x['act_keep']].mean()).backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        for p in [model.dynamics.score.weight, model.dynamics.blocks[0].query.weight]:
            self.assertGreater(p.grad.norm().item(), 0)

    def test_archive_boundary(self):
        import json
        import zlib
        from .v3_train import split, batches
        import random
        with TemporaryDirectory() as folder:
            for i in range(4):
                rows = [{"global":{"round":1}, "chosen":0, "legal_actions":[{},{}],
                         "old_logp":-1., "file":i} for _ in range(3)]
                game = dict(seed=i//2, agents=["rule","transformer"], seat=1, actions=rows)
                (Path(folder)/f"{i}.json.z").write_bytes(zlib.compress(json.dumps(game).encode()))
            train, valid = split(Path(folder), 0, 42)
            self.assertEqual(len(train), 2)
            self.assertEqual(len(valid), 2)
            self.assertNotEqual(int(train[0].name[0])//2, int(valid[0].name[0])//2)
            pairs = [pair for batch in batches(train+valid, 3, random.Random(1)) for pair in batch]
            self.assertEqual(len(pairs), 8)
            self.assertTrue(all(a["file"] == b["file"] for a,b in pairs))
