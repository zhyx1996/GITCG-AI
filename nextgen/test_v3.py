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

class HorizonTest(unittest.TestCase):
    def test_chain_and_response(self):
        from copy import deepcopy
        from .horizons import targets, public_board
        row = sample()[0]
        rows = [deepcopy(row) for _ in range(7)]
        for i,(r,seat) in enumerate(zip(rows,[0,0,1,1,0,1,0])):
            r["provenance"].update(step=i,seat=seat)
            r["global"]["round"] = 1+int(i>=5)
            r["entities"][0]["features"]["dice_count"] = 8-i
        labels = targets(rows)
        self.assertEqual(labels[0]["reach"], [1,1,1])
        self.assertEqual(labels[0]["chain"], public_board(rows[2],0))
        self.assertEqual(labels[0]["return"], public_board(rows[4],0))
        self.assertEqual(labels[0]["round"], public_board(rows[5],0))
        self.assertEqual(labels[0]["first"],0)
        self.assertNotIn("chain",labels[4])
        self.assertEqual(labels[-1],{})
        with self.assertRaises(ValueError):
            targets(rows[1:])

    def test_horizon_gradients(self):
        from .horizons import targets
        rows = sample()
        for row,label in zip(rows,targets(rows)):
            row['horizons_v1'] = label
            row['outcome'] = .5
        cfg = Config(width=32,heads=4,layers=1)
        teacher = LedgerPolicy(cfg).eval()
        model = V3Policy.from_v2(teacher.state_dict(),cfg=cfg)
        *_, heads = supervised_step(model,teacher,transitions(rows)[:12],Catalog(),horizons=True)
        self.assertEqual(set(heads),{'chain','return','round','reply','first','outcome','combat','reach'})
        sum(heads.values()).backward()
        forecast = model.dynamics.forecast
        for head in [*forecast.boards.values(), forecast.events, forecast.error]:
            self.assertGreater(head[-1].weight.grad.norm().item(),0)

    def test_gate_inputs_and_gradient_isolation(self):
        from .v3 import Dynamics, FORECAST_SIZE
        d = Dynamics(32)
        a = torch.randn(2,5,32,requires_grad=True)
        future = torch.randn_like(a,requires_grad=True)
        value = torch.tensor([-2.,2.],requires_grad=True)
        raw, uncertainty = d.forecast(future)
        self.assertEqual(raw.shape,(2,5,FORECAST_SIZE))
        self.assertTrue((uncertainty>0).all())
        self.assertEqual(d.correction(a,future,value).abs().sum().item(),0)
        torch.nn.init.ones_(d.score.weight)
        inputs = []
        hook = d.gate.register_forward_pre_hook(lambda _,x: inputs.append(x[0].detach()))
        d.correction(a,future,value).sum().backward()
        hook.remove()
        torch.testing.assert_close(inputs[0][:,:,-4],value.detach().sigmoid()[:,None].expand(2,5))
        torch.testing.assert_close(inputs[0][:,:,-3:],uncertainty)
        self.assertIsNone(value.grad)
        self.assertIsNone(future.grad)
        self.assertGreater(d.gate[0].weight.grad.norm().item(),0)
        self.assertTrue(all(p.grad is None for p in d.forecast.parameters()))
    def test_ko_and_return(self):
        from copy import deepcopy
        from .horizons import targets, WIDTH
        row=sample()[0]
        rows=[deepcopy(row) for _ in range(5)]
        for i,(r,seat,verb) in enumerate(zip(rows,[0,1,1,1,0],
                ["use_skill","choose_active","tune","switch","tune"])):
            r["provenance"].update(step=i,seat=seat)
            r["phase"]="forced_switch" if i==1 else "action"
            r["legal_actions"]=[dict(verb=verb,features=dict(fast=int(verb=="tune")))]
            r["chosen"]=0
        out=targets(rows,complete=True)
        self.assertEqual(out[0]["reply"],3)
        self.assertEqual(out[0]["combat"],1)
        self.assertEqual(out[0]["reach"],[1,1,0])
        self.assertEqual(out[1],{})
        self.assertEqual(out[-1]["reach"],[0,0,0])
        self.assertNotIn("reach",targets(rows)[-1])
        self.assertEqual(len(out[0]["return"]),WIDTH)
        self.assertEqual(len(targets(rows,detailed=False)[0]["return"]),10)
        rows[-1]["global"]["round"]+=1
        self.assertEqual(targets(rows)[0]["reach"],[1,0,1])

    def test_mixed_labels(self):
        from .v3 import horizon_loss
        from .horizons import WIDTH
        model=V3Policy(cfg=Config(width=32,heads=4,layers=1))
        rows=[dict(horizons_v1=dict(chain=[0]*10)),
              dict(horizons_v2=dict(chain=[1]*WIDTH,reach=[1,0,0])),
              dict(outcome=1.)]
        losses=horizon_loss(model,torch.zeros(3,1,32),torch.zeros(3,dtype=torch.long),rows)
        self.assertEqual(set(losses),{"chain","reach","outcome"})
        self.assertTrue(torch.isfinite(sum(losses.values())))

    def test_mixed_phase_collation(self):
        import numpy as np
        from .rollout_pool import collate
        a=dict(act=np.zeros((6,5)))
        b=dict(act=np.zeros((2,5)),retained=np.ones((2,8)))
        c=dict(act=np.zeros((3,5)),option_vectors=np.ones((3,512)))
        for rows in ([a,b,c],[b,c,a]):
            x=dict(collate(rows))
            self.assertEqual(x["retained"].shape,(3,6,8))
            self.assertEqual(x["option_vectors"].shape,(3,6,512))
            self.assertEqual(x["retained"].sum().item(),16)
