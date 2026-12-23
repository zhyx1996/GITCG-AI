"""Independent matched-seat arena evaluation for the V2 warm start."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

from .ppo_suite import DeckPool, evaluation_jobs, eval_play, summarize, write_json


ROOT = Path("runs/v2-arena-eval-v1")
MODELS = {
    "G2-last": "runs/ppo-g-v1/G2/last.pt",
    "H1-best": "runs/h1-10000/best.pt",
    "V2-joint-best": "runs/v2-joint-01/best.pt",
}
BASE = 18274391
ARENA_GAMES = 100
WORKERS = 6


def key(row):
    return f"{row['opponent']}:{row['seed']}:{row['seat']}"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    jobs = evaluation_jobs(DeckPool(), "unused", 1, ARENA_GAMES, True, base=BASE)
    assert len(jobs) == 612
    manifest = dict(base_seed=BASE, arena_games=ARENA_GAMES, total_games=len(jobs) * len(MODELS),
                    models={name: dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
                            for name, path in MODELS.items()},
                    top_p=0.8, device="cuda", weighted_score="expert .65 / dstcg .20 / rule .10 / expert-mirror .05")
    path = ROOT / "manifest.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == manifest, "evaluation manifest changed"
    else:
        write_json(path, manifest)
    os.environ["GI_TCG_INFERENCE_DEVICE"] = "cuda"
    torch_mod = __import__("torch")
    torch_mod.set_num_threads(2)
    start = time.time()
    results = {name: {} for name in MODELS}
    for name in MODELS:
        file = ROOT / f"{name}.jsonl"
        if file.exists():
            for line in file.read_bytes().splitlines():
                row = json.loads(line)
                results[name][key(row)] = row
            print(name, "loaded", len(results[name]), flush=True)
    def pending():
        return [(name, job) for name in MODELS for job in jobs if key(eval_play.__annotations__.get("unused", job)[0:0] if False else job) not in results[name]]
    # Derive the key directly from a job so resumed rows match their original schedule.
    def job_key(job):
        seed, opponent, seat = job[:3]
        return f"{opponent}:{seed}:{seat}"
    def work():
        out=[]
        for name in MODELS:
            for job in jobs:
                if job_key(job) not in results[name]:
                    out.append((name, job[:5] + (MODELS[name],)))
        return out
    with ProcessPoolExecutor(WORKERS) as pool:
        todo = work()
        futures = {pool.submit(eval_play, job): (name, job) for name, job in todo}
        print("started", len(todo), "remaining", flush=True)
        for future in as_completed(futures):
            name, job = futures[future]
            row = future.result()
            if row.get("engine_error"):
                raise RuntimeError(f"retryable failure {name} {job[:3]}: {row}")
            results[name][key(row)] = row
            with (ROOT / f"{name}.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            done = sum(len(x) for x in results.values())
            if done % 18 == 0 or done == len(futures) + (len(MODELS)*len(jobs)-len(futures)):
                print(json.dumps(dict(done=done, total=len(MODELS)*len(jobs), elapsed=round(time.time()-start), name=name, won=row["won"])), flush=True)
    summary = {}
    for name in MODELS:
        assert len(results[name]) == len(jobs)
        rows = list(results[name].values())
        summary[name] = dict(summary=summarize(rows), games=rows)
    write_json(ROOT / "summary.json", summary)
    for name in MODELS:
        print(name, json.dumps(summary[name]["summary"], ensure_ascii=False), flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
