"""Run matched PPO comparisons for MCP value supervision with and without winning actions."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path("runs/ppo-g-v1")
BASE = Path("runs/ppo-split-v1/F2/last.pt")


def supervise(label, args):
    path = ROOT / (label + ".log")
    for attempt in range(5):
        with path.open("a", encoding="utf8") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", *args],
                                     stdout=log, stderr=subprocess.STDOUT)
            print(label, child.pid, attempt, flush=True)
            last = time.monotonic()
            previous = None
            while child.poll() is None:
                beat = ROOT / label / "heartbeat.json"
                stamp = (path.stat().st_size, beat.stat().st_mtime_ns if beat.exists() else 0)
                if stamp != previous:
                    previous, last = stamp, time.monotonic()
                if time.monotonic() - last > 900:
                    child.terminate()
                    child.wait()
                    raise RuntimeError("stalled " + label)
                time.sleep(10)
            if child.returncode == 0:
                return
        time.sleep(10)
    raise RuntimeError("failed " + label)


def train():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, split in (("G1", True), ("G2", True)):
        args = ["nextgen.ppo_suite", str(BASE), str(ROOT / name), "--mcp-group", name,
                "--total-games", "4096", "--batch-games", "256", "--eval-every", "256",
                "--update-games", "32", "--eval-repeats", "1", "--eval-arena-games", "12",
                "--eval-seed", "11405103", "--payload-seed", "1140100", "--workers", "6",
                "--inference-gpu"]
        if split:
            args.append("--split-value")
        supervise(name, args)
        state = json.loads((ROOT / name / "state.json").read_text("utf8"))
        if state["batch"] != 16 or len(state["history"]) != 17:
            raise RuntimeError(name + " finished with invalid state")
        if not (ROOT / name / "last.pt").is_file():
            raise RuntimeError(name + " is missing last checkpoint")
        print(name, "selected", state["selected"]["label"], flush=True)
    evaluate()


def evaluate():
    from .recheck import main
    from .ppo_suite import summarize, write_json
    models = {
        "F2-last": str(BASE),
        "G1-best": (ROOT / "G1" / "best.pt").as_posix(),
        "G1-last": (ROOT / "G1" / "last.pt").as_posix(),
        "G2-best": (ROOT / "G2" / "best.pt").as_posix(),
        "G2-last": (ROOT / "G2" / "last.pt").as_posix(),
    }
    out = ROOT / "heldout"
    main(out, models, base=11408801, workers=6)
    write_json(out / "summary.json", {
        key: summarize(json.loads((out / (key + ".json")).read_text("utf8"))["games"])
        for key in models
    })
    print("completed", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["eval"]:
        evaluate()
    else:
        train()
