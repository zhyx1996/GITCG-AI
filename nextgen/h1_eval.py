"""Matched H1 vs G2 control on independent seeds."""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from .h1_train import ROOT, INIT
from .ppo_suite import evaluation_jobs, eval_play, DeckPool, write_json


def main(name):
    cp = {"control":INIT,"best":ROOT/"best.pt"}[name]
    os.environ["GI_TCG_INFERENCE_DEVICE"]="cuda"
    jobs = evaluation_jobs(DeckPool(),str(cp),1,12,True,base=9132701)
    results = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(eval_play,jobs):
            assert not r.get("engine_error"),r
            results.append(r)
            if len(results)%12==0:
                print(name,len(results),flush=True)
    write_json(ROOT/f"{name}-eval.json",dict(hash=sha256(cp.read_bytes()).hexdigest(),games=results))
    for o in ("rule","dstcg","expert","expert-mirror"):
        group=[r for r in results if r["opponent"]==o]
        print(o,sum(r["won"] for r in group),len(group))


if __name__=="__main__":
    main(sys.argv[1])
