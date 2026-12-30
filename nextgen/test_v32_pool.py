from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

from arena.pool import DeckPool
from .v32_pool import COUNTS, HISTORY, schedule, warmup


class V32PoolTest(TestCase):
    def test_counts_seats_and_frozen_rivals(self):
        pool = DeckPool()
        decks = [dict(id=f"d{i}") for i in range(17)]
        for n in (0,1,63):
            jobs = list(schedule(n,pool,str,100,decks))
            self.assertEqual(Counter(x["label"] for x in jobs),COUNTS)
            self.assertEqual(len({j["seed"] for j in jobs}),224)
            self.assertEqual(len({(j["seed"],j["seat"]) for j in jobs}),256)
            for name,count in COUNTS.items():
                self.assertEqual(sum(j["seat"] for j in jobs if j["label"]==name),count//2)
            for j in jobs:
                if j["label"] == "current":
                    self.assertEqual(j["opponent"],"transformer")
                    self.assertIsNone(j["rival"])
                if j["label"] == "recent":
                    self.assertIn(j["rival"],[str(i) for i in range(max(0,n-4),n)] or [HISTORY[0]])

    def test_league_and_retirement(self):
        from .deck_league import review, summarize
        pool = DeckPool()
        decks = [dict(id=f"d{i}",characters=[100+i],cards=[]) for i in range(17)]
        records = []
        for n in range(16):
            jobs = list(schedule(n,pool,str,100,decks))
            self.assertEqual([j["index"] for j in jobs],list(range(256*n,256*(n+1))))
            for j in jobs:
                if j["label"] not in ("current","expert"):
                    continue
                ids = [d["id"] for d in j["decks"]]
                records.append(dict(j,decks=ids[::-1] if j["seat"] else ids,
                                    outcome=int(ids[0]!="d10")))
        summary = summarize(records)
        from .v32_pool import legacy_pool
        eligible = legacy_pool(pool,decks)
        probes = summary.keys() & eligible.keys()
        self.assertEqual(len(probes),2)
        for k in probes:
            self.assertEqual(summary[k]["pairs"],32)
            self.assertGreaterEqual(summary[k]["expert_games"],32)
        self.assertFalse(review(summary,summary,{"d10"},eligible)["retired"])
        self.assertFalse(any(d["id"] in probes for j in schedule(0,pool,str,100,decks,probes)
                             for d in j["decks"]))
        self.assertEqual(len(summary),19)
        self.assertGreaterEqual(summary["d10"]["pairs"],24)
        self.assertEqual(review(summary,summary,[])["removed"],[])
        self.assertEqual(review(summary,summary,[],{"d10"})["removed"],["d10"])
        weak = {key: summary["d10"] for key in ("a", "b", "c", "protected")}
        self.assertEqual(review(weak,weak,{"old"},{"old","a","b","c"})["retired"],
                         ["a","b","c","old"])
        self.assertFalse(review(summary,{},[])["removed"])
        for n in range(32,64):
            jobs = list(schedule(n,pool,str,100,decks,{"d10","d3"}))
            self.assertTrue({"d10","d3"} <= {d["id"] for j in jobs for d in j["decks"]})

    def test_warmup_is_idempotent_and_respects_kl(self):
        opt = SimpleNamespace(param_groups=[dict(lr=3e-5),dict(lr=3e-6)])
        warmup(opt,0)
        warmup(opt,0)
        self.assertEqual([g["lr"] for g in opt.param_groups],[7.5e-6,1e-6])
        opt.param_groups[0]["warmup_base"] *= .5
        warmup(opt,3)
        self.assertEqual([g["lr"] for g in opt.param_groups],[1.5e-5,3e-6])
        warmup(opt,20)
        self.assertEqual(opt.param_groups[0]["lr"],1.5e-5)
