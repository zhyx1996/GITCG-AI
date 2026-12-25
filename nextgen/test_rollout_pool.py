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
        s.table = torch.zeros(1)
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
