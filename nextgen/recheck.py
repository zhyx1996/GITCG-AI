"""Paired GPU evaluation. Resume only identical experiments."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
from hashlib import sha256

import torch
from arena.pool import DeckPool
from .ppo_suite import eval_play, evaluation_jobs, require

MODELS = dict(gpu500="runs/gpu500/best.pt", control="runs/balance01/control/best.pt",
              r6="runs/ppo-control-best/best.pt",
              b7="runs/ppo-2048-r2/batch-007/selected.pt",
              b8="runs/ppo-2048-r2/batch-008/selected.pt")


def play(job):
    require(torch.cuda.is_available(), "missing GPU")
    return eval_play(job)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), "utf8")
    tmp.replace(path)


def main(out=Path('runs/recheck-five-v1'), models=MODELS, base=9217301, workers=6):
    os.environ["GI_TCG_INFERENCE_DEVICE"] = "cuda"
    out.mkdir(parents=True, exist_ok=True)
    jobs = evaluation_jobs(DeckPool(), None, 2, 24, True, base=base)
    manifest = dict(models={k: sha256(Path(v).read_bytes()).hexdigest()
                            for k,v in models.items()}, jobs=jobs)
    path = out / "manifest.json"
    if path.exists():
        require(json.loads(path.read_text()) == json.loads(json.dumps(manifest)), "changed inputs")
    else:
        save(path, manifest)
    pairs = list(range(0, len(jobs), 2))
    with ProcessPoolExecutor(workers) as pool:
        for attempt in range(5):
            pending = {}
            for i in pairs:
                for j in (i, i+1):
                    for label, cp in models.items():
                        file = out / f"{j:03}-{label}-{attempt}.json"
                        if not file.exists():
                            seed, *rest = jobs[j][:-1]
                            if attempt % 2:
                                rest[1] = 1 - rest[1]
                            pending[pool.submit(play, (seed + attempt*1000003, *rest, cp))] = file
            for count, future in enumerate(as_completed(pending), 1):
                row = future.result()
                save(pending[future], dict(row, retry=attempt))
                if count % 10 == 0:
                    print(count, len(pending), attempt, flush=True)
            retry = []
            for i in pairs:
                rows = [json.loads((out / f"{j:03}-{label}-{attempt}.json").read_text())
                        for j in (i,i+1) for label in models]
                if any(r.get("engine_error") for r in rows):
                    retry.append(i)
                else:
                    save(out / f"pair-{i}.json", rows)
            pairs = retry
            if not pairs:
                break
        require(not pairs, "paired retries exhausted")
    rows = [r for p in sorted(out.glob("pair-*.json")) for r in json.loads(p.read_text())]
    require(len(rows)==len(jobs)*len(models), "missing games")
    for label, cp in models.items():
        group = [r for r in rows if r["checkpoint"]==cp]
        scores = {}
        for kind in ("rule","dstcg","expert","expert-mirror"):
            games = [r for r in group if r["opponent"]==kind]
            scores[kind] = [sum(r["won"] for r in games),len(games)]
        print(label, scores, flush=True)
        save(out / (label+".json"),dict(scores=scores,games=group))


if __name__ == "__main__":
    main()
