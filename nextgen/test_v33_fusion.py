import unittest
from collections import Counter
import torch
from arena.pool import DeckPool
from .v32 import V32Policy
from .v33_fusion import LegacyFusionPolicy
from .v32_pool import schedule, STRONG_COUNTS


class FusionTest(unittest.TestCase):
    def test_upgrade_and_control(self):
        old = V32Policy().eval()
        new = LegacyFusionPolicy().eval()
        new.inherit(old.state_dict())
        d = new.dynamics
        w = new.cfg.width
        a = torch.randn(2, 3, w, requires_grad=True)
        s = torch.randn(2, 4, w, requires_grad=True)
        f = torch.randn_like(a, requires_grad=True)
        v = torch.randn(2, requires_grad=True)
        base = old.dynamics.correction(a, f, v, s)
        y = d.correction(a, f, v, s)
        self.assertTrue(torch.equal(base, y))
        opt = torch.optim.SGD(d.fusion.parameters(), lr=.01)
        (y[:,0] - y[:,1]).sum().backward()
        self.assertIsNone(f.grad)
        self.assertIsNone(s.grad)
        self.assertIsNone(v.grad)
        self.assertTrue(all(p.grad is None for p in d.forecast.parameters()))
        opt.step()
        trained = d.correction(a, f, v, s)
        self.assertFalse(torch.equal(base.softmax(-1), trained.softmax(-1)))
        d.fusion.enabled = False
        self.assertTrue(torch.equal(base, d.correction(a, f, v, s)))
        with self.assertRaises(ValueError):
            new.inherit(new.state_dict())

    def test_opponents(self):
        decks = [dict(id=str(i)) for i in range(17)]
        jobs = list(schedule(3, DeckPool(), str, 100, decks, strong=True))
        self.assertEqual(Counter(j["label"] for j in jobs), STRONG_COUNTS)
        self.assertEqual(len(jobs), 256)
        for label,count in STRONG_COUNTS.items():
            self.assertEqual(sum(j["seat"] for j in jobs if j["label"]==label), count//2)
