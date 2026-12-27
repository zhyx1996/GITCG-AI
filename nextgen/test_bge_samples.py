from pathlib import Path
import json,random,unittest,zlib
from tempfile import TemporaryDirectory
from .bge_samples import SLOTS,partition,sample,select_pairs,sources


class SamplingTests(unittest.TestCase):
    def test_partitions_and_reservoir(self):
        with TemporaryDirectory() as d:
            def game(part,n,cid,amount):
                seed=next(i for i in range(n,n+200) if partition(i)==part)
                f=Path(d)/str(n)
                row=dict(entities=[dict(ref=k,kind="character",features=dict(hp=9,active=0,aura_count=0)) for k in SLOTS],
                         legal_actions=[dict(action_id=f"skill/{cid}")],preview_v1=[[[1,0,0,0,0,0,0]]])
                f.write_bytes(zlib.compress(json.dumps(dict(seed=seed,seat=0,decks=["a","b"],actions=[row]*amount)).encode()))
                return f
            main=game("train",0,1,150)
            val=game("valid",200,2,1)
            extra=[main,game("valid",400,2,1),game("train",600,3,3),game("train",800,1,1)]
            groups=[("main",[main,val]),("extra",extra)]
            parts={1:"train",2:"valid",3:"train"}
            banks,report=sample(groups,parts)
            self.assertEqual((banks,report),sample(groups,parts))
            self.assertEqual(report["available"],{1:150,2:1,3:3})
            self.assertEqual(len(banks["train"][1]),128)
            self.assertEqual(len(list(select_pairs(banks["train"],[1,3],[0,1],True,random.Random(1)))),2)
            self.assertEqual(len(list(select_pairs(banks["train"],[1,3],[0,1],False,None))),131)

    def test_fail_closed(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"environment.json").write_text(json.dumps(dict(rules="v7.3.0",cards="a",definitions="b")))
            with self.assertRaisesRegex(ValueError,"incompatible"):
                sources(root,16384,[],"other","b")
            with self.assertRaisesRegex(ValueError,"waiting"):
                sources(root,16384,[],"a","b")
