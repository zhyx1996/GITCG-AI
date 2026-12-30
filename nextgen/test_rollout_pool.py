import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents import inference
from .rollout_pool import DeviceServer, collate


class RolloutTest(unittest.TestCase):
    def test_padding(self):
        rows = [dict(targets=np.ones(shape, np.int64), act_keep=np.ones(shape[0], bool))
                for shape in [(1, 3), (2, 1)]]
        x = dict(collate(rows))
        self.assertEqual(x['targets'].tolist(), [[[1,1,1],[0,0,0]],[[1,0,0],[1,0,0]]])
        self.assertEqual(x['act_keep'].tolist(), [[True,False],[True,True]])

    def test_interleaved_streams(self):
        class Fake:
            def __call__(self, scores, act_keep):
                return (scores,)
        def request(pipe, token, n):
            return (pipe, token, 123, 1., dict(scores=np.arange(n,dtype=np.float32), act_keep=np.ones(n,bool)))
        s = DeviceServer(torch.device('cpu'), [], 8, 0)
        s.tables[None] = torch.zeros(1)
        a, b = request(0, 'a', 3), request(1, 'b', 6)
        with patch.object(s, 'load', return_value=(Fake(),None)):
            expected = [s.predict(None,[a])[0] for _ in range(8)]
            s.generators.clear()
            observed = []
            for i in range(8):
                observed.append(s.predict(None,[b,a])[1])
                s.predict(None,[request(1,str(i),4)])
            self.assertEqual(observed,expected)

    def test_private_row_rejected_before_dispatch(self):
        with patch.object(inference,'rollout_pipe') as pipe:
            bot = inference.Inference(checkpoint=__file__)
            with self.assertRaisesRegex(ValueError,'private'):
                bot.decide(dict(schema=inference.VERSION,row=dict(legal_actions=[{}],
                    entities=[dict(side='opponent',kind='hand_card')])))
            pipe.send.assert_not_called()

class RotationTest(unittest.TestCase):
    def test_rotation(self):
        from collections import Counter
        from .v32_pool import focus_jobs, B_HISTORY
        pool = [({"id": str(i)}, 128) for i in range(2)]
        with patch("nextgen.v32_pool.focus_pool", return_value=pool):
            for n in range(2):
                jobs = list(focus_jobs(n, str, 42, [], rotate=True))
                old = list(focus_jobs(n, str, 42, []))
                self.assertEqual(Counter(j["rival"] for j in jobs if j["rival"]),
                                 Counter({p:32 for p in B_HISTORY[2*n:2*n+2]}))
                self.assertEqual([dict(j,rival=None) for j in jobs],
                                 [dict(j,rival=None) for j in old])
                for a,b in zip(jobs[::2],jobs[1::2]):
                    self.assertEqual((a["rival"],a["seed"]), (b["rival"],b["seed"]))

    def test_cache(self):
        from pathlib import Path
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        s = DeviceServer(torch.device("cpu"), [], 8, 0)
        with TemporaryDirectory() as tmp, patch.object(inference,"_load_policy",return_value=(None,None)):
            keys = []
            for i in range(7):
                path = Path(tmp)/str(i)
                path.touch()
                key = (str(path), path.stat().st_mtime_ns, 0)
                keys.append(key)
                s.load(key)
                self.assertEqual(s.features(key,SimpleNamespace(features=torch.tensor(i))).item(),i)
            self.assertNotIn(keys[0],s.tables)
            self.assertEqual(s.stats["evictions"],1)
            for key in keys[1:]:
                s.load(key)
            self.assertEqual(s.stats["loads"],7)
