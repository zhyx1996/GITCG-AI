import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from . import v2_online as m

class SchedulingTest(unittest.TestCase):
    def test_rotating_seeds(self):
        roster = [dict(id=str(i),characters=[i,100,200]) for i in range(6)]
        arena = m.DeckPool()
        with TemporaryDirectory() as tmp, patch.multiple(m,ROOT=Path(tmp),MULTI=roster,digest=lambda p:'test'):
            seen=set()
            for n in (0,4,8):
                jobs=[]
                class Pool:
                    def submit(self,fn,job):
                        jobs.append(job)
                with patch.object(m,'as_completed',side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        m.assess(Pool(),arena,n)
                pairs=Counter((d['id'],b['id']) for seed,opp,seat,d,b,cp in jobs if opp=='expert')
                self.assertEqual(len(pairs),42)
                self.assertEqual(set(pairs.values()),{2})
                self.assertEqual(len(jobs),140)
                seeds={j[0] for j in jobs}
                self.assertFalse(seen & seeds)
                seen.update(seeds)
    def test_acceptance(self):
        from concurrent.futures import Future
        from .multi_audit import audit
        roster=[dict(id=str(i),characters=[i,100,200]) for i in range(6)]
        class Pool:
            def submit(self,fn,job):
                seed,opp,seat,d,b,cp=job
                f=Future()
                f.set_result(dict(seed=seed,opponent=opp,seat=seat,won=True,
                                  decks=[d['id'],b['id']][::1-2*seat]))
                return f
        with TemporaryDirectory() as tmp, patch.multiple(m,ROOT=Path(tmp),MULTI=roster,digest=lambda p:'test'):
            for n in (0,64):
                m.assess(Pool(),m.DeckPool(),n,True)
            report=audit(Path(tmp)/'heldout',roster,[0,64])[64]
            self.assertTrue(report['kaveh_target'] and report['new_target'])
            self.assertEqual(report['random_result'],'pass')
