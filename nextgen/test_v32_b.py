from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
import torch
from arena.pool import DeckPool
from .v32_pool import schedule, B_COUNTS
from .v3 import horizon_loss, WIDTH, FORECAST_SIZE


class StageB(TestCase):
    def test_schedule(self):
        pool = DeckPool()
        decks = [dict(id=str(i)) for i in range(17)]
        for n in (0,1,31,32,63):
            jobs = list(schedule(n,pool,str,100,decks,stage_b=True))
            self.assertEqual([j["index"] for j in jobs],list(range(n*256,(n+1)*256)))
            for seat in (0,1):
                self.assertEqual(Counter(j["label"] for j in jobs if j["seat"]==seat),
                                 {k:v//2 for k,v in B_COUNTS.items()})
            for a,b in zip(jobs[:76:2],jobs[1:76:2]):
                self.assertEqual((a["seed"],a["decks"]),(b["seed"],b["decks"]))

    def test_round(self):
        model = SimpleNamespace(dynamics=SimpleNamespace(forecast=lambda x:
            (torch.zeros(1,FORECAST_SIZE),torch.ones(1,3))))
        def loss(verb,ended,scale):
            row = {"global":{"opp_ended_round":ended},"legal_actions":[dict(verb=verb)],
                   "chosen":0,"horizons_v2":{"round":[1.]*WIDTH}}
            return horizon_loss(model,torch.zeros(1,1,1),[0],[row],early_scale=scale)["round"]
        base = loss("end_round",False,None)
        torch.testing.assert_close(loss("end_round",False,.3),base*.3)
        torch.testing.assert_close(loss("end_round",True,.3),base)
        torch.testing.assert_close(loss("use_skill",False,.3),base)
