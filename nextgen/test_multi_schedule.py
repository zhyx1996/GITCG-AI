import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from . import v2_online as m

class SchedulingTest(unittest.TestCase):
    def test_v33_extra_coverage_and_pairing(self):
        import json
        from .multi_audit import additional_pairs, compare
        from .v32_pool import focus_pool, roster
        path = Path("runs/kaveh-check-02/selected.json")
        if not path.is_file():
            self.skipTest("local roster unavailable")
        multi = json.loads(path.read_bytes())
        jobs = list(additional_pairs(multi, 356932100, "test"))
        counts = Counter((a["id"], b["id"]) for _,_,_,a,b,_ in jobs)
        self.assertEqual(len(jobs), 72)
        self.assertEqual(set(counts.values()), {2})
        covered = {d["id"] for d in multi} | {"kaveh"} | {k[0] for k in counts}
        self.assertTrue(all(d["id"] in covered for d,_ in focus_pool(roster(multi))))
        bad = {(1, 0, "a", "b"): 1, (1, 1, "a", "c"): 0}
        with self.assertRaisesRegex(ValueError, "matching seat"):
            compare(bad, bad)

    def test_resume_rejects_wrong_trajectory(self):
        job = dict(decks=[dict(id="a"),dict(id="b")],seat=1,seed=42,index=10,
                   opponent="expert",rival=None,label="expert")
        row = dict(old_logp=-1.,sampling_top_p=1., card_details={},own_modifiers=[],
                   phase="action", legal_actions=[{},{}], chosen=1, payment_version=32,
                   pay31=[[0,[],[],0.],[1,[],[],0.]], joint_chosen=1, outcome=1.)
        game = dict(job,decks=["b","a"],agents=["expert","transformer"],
                    winner=1,outcome=1.,actions=[row])
        m.validate_rollout(job,game)
        for change in (dict(seed=43),dict(decks=["a","b"]),dict(actions=[{}]),dict(rival="stale")):
            with self.assertRaisesRegex(ValueError,"manifest"):
                m.validate_rollout(job,dict(game,**change))
        for bad in (dict(joint_chosen=0),dict(chosen=-1),dict(old_logp=float("nan")),
                    dict(old_logp=.1),dict(phase="roll"),dict(outcome=0.)):
            with self.assertRaisesRegex(ValueError,"manifest"):
                m.validate_rollout(job,dict(game,actions=[dict(row, **bad)]))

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
            report=audit(Path(tmp)/'heldout',roster,[0,64],m.DeckPool())[64]
            self.assertTrue(report['kaveh_target'] and report['new_target'])
            self.assertEqual(report['random_result'],'pass')
