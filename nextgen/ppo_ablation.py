"""Run the three PPO arms and a fresh paired evaluation of their best checkpoints."""
from pathlib import Path
import subprocess
import sys
import json
import time

ROOT = Path("runs/e-ppo-bc-v1")
BASE = "runs/scale5000-v1/E/best.pt"
ARMS = dict(E1=0.,E2=.1,E3=.2)


def supervise(label, args):
    path = ROOT/(label+".log")
    for attempt in range(3):
        with path.open("a",encoding="utf8") as log:
            child = subprocess.Popen([sys.executable,"-u","-m",*args],stdout=log,stderr=subprocess.STDOUT)
            print(label,child.pid,attempt,flush=True)
            last = time.monotonic()
            previous = None
            while child.poll() is None:
                beat = ROOT/label/"heartbeat.json"
                stamp = (path.stat().st_size,beat.stat().st_mtime_ns if beat.exists() else 0)
                if stamp != previous:
                    previous,last = stamp,time.monotonic()
                if time.monotonic()-last > 900:
                    child.terminate()
                    child.wait()
                    raise RuntimeError("stalled "+label)
                time.sleep(10)
            if child.returncode == 0:
                return
        time.sleep(10)
    raise RuntimeError("failed "+label)


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,w in ARMS.items():
        supervise(name,["nextgen.ppo_suite",BASE,str(ROOT/name),"--matched",
                       "--total-games","1024","--batch-games","128","--eval-every","128",
                       "--update-games","32","--eval-repeats","1","--eval-arena-games","12",
                       "--eval-seed","5089123","--payload-seed","813700","--workers","6",
                       "--inference-gpu","--bc-weight",str(w)])
        state = json.loads((ROOT/name/"state.json").read_text())
        assert state["batch"]==8 and len(state["history"])==9
        print(name,"selected",state["selected"]["label"],flush=True)
    supervise("heldout",["nextgen.ppo_ablation","eval"])
    print("completed",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        run()
    else:
        from .recheck import main
        from .ppo_suite import summarize,write_json
        models = dict(E0=BASE,**{name:(ROOT/name/"best.pt").as_posix() for name in ARMS})
        out = ROOT/"heldout"
        main(out,models,base=7812901,workers=6)
        write_json(out/"summary.json",{k:summarize(json.loads((out/(k+".json")).read_text())["games"])
                                       for k in models})
