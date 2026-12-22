"""Audit saved paired matches and estimate paired win-rate differences by matchup."""
import json
from hashlib import sha256
from pathlib import Path
import random

from .recheck import MODELS
from .ppo_suite import require, summarize, write_json


def audit(out,models=MODELS):
    manifest = json.loads((out / "manifest.json").read_text())
    results = {}
    for name, cp in models.items():
        require(sha256(Path(cp).read_bytes()).hexdigest() == manifest["models"][name],
                "checkpoint changed")
        data = json.loads((out / (name + ".json")).read_text())["games"]
        key = lambda r: (r["opponent"],r["seed"]-r["retry"]*1000003,r["seat"])
        index = {key(r): r for r in data}
        require(len(index) == len(data) == len(manifest["jobs"]), "missing or duplicate game")
        rows = []
        for seed, opp, seat, learner, rival, _ in manifest["jobs"]:
            r = index[opp,seed,seat]
            require(r["checkpoint"] == cp and r["agents"][seat] == "transformer"
                    and r["agents"][1-seat] == opp.split("-")[0]
                    and r["decks"][seat] == learner["id"]
                    and r["decks"][1-seat] == rival["id"]
                    and r["won"] == (r["winner"] == seat), "invalid game")
            if seat:
                require(rows[-1]["seed"] == r["seed"], "seat seed mismatch")
            rows.append(r)
        results[name] = rows
    base = results["gpu500"]
    rng = random.Random(1337)
    report = {}
    for name,rows in results.items():
        require([r["seed"] for r in rows] == [r["seed"] for r in base], "unpaired")
        report[name] = summary = summarize(rows)
        for opp in ("rule","dstcg","expert","expert-mirror"):
            subset = [r for r in rows if r["opponent"] == opp]
            summary[opp]["seat_wins"] = [sum(g["won"] for g in subset if g["seat"]==s)
                                         for s in range(2)]
            summary[opp]["draws"] = sum(g["winner"] is None for g in subset)
            diffs = [r["won"] - b["won"] for r,b in zip(rows,base) if r["opponent"]==opp]
            pairs = [(a+b)/2 for a,b in zip(diffs[::2],diffs[1::2])]
            n = len(pairs)
            samples = sorted(sum(rng.choices(pairs,k=n))/n for _ in range(5000))
            summary[opp]["delta_vs_gpu500_ci95"] = [samples[125],samples[4874]]
        print(name,round(summary["score"],4),[(k,v["wins"],v["seat_wins"],v["draws"])
                                             for k,v in summary.items() if k!="score"])
    write_json(out / "audit.json", report)


if __name__ == "__main__":
    audit(Path("runs/recheck-five-v1"))
