"""Collect visible V2 PPO trajectories before running the joint update.

Each output file contains only the acting seat's decision rows.  The rows keep
the exact behavior log probability used during sampling and the simulator's
candidate preview labels.  No optimizer step is performed by this module.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import random
import time
import zlib

from bridge import require
from arena.match import match, RULES
from arena.pool import DeckPool
from .ppo_suite import (
    DECKS, EXPERTS, arrange_cards, plan_decks, retryable_engine_error,
)


INIT = Path("runs/v2-joint-01/best.pt")
DEFAULT_OUT = Path("runs/v2-ppo-corpus-01")
DEFAULT_TOTAL = 10_000
DEFAULT_SEED = 92310421

# This is the H2 pool already used for the V2 roadmap.  The labels are kept in
# the corpus even when both seats are transformer instances at runtime.
POOL_WEIGHTS = dict(expert=40, history=25, recent=15, openshen=15, dstcg=5)
HISTORY = (
    "runs/ppo-g-v1/G1/best.pt",
    "runs/ppo-g-v1/G1/last.pt",
    "runs/ppo-g-v1/G2/best.pt",
    "runs/ppo-g-v1/G2/last.pt",
    "runs/h1-10000/best.pt",
)


def weighted_pool(size):
    counts = {key: size * weight // 100 for key, weight in POOL_WEIGHTS.items()}
    remainder = size - sum(counts.values())
    order = sorted(POOL_WEIGHTS, key=lambda key: -(size * POOL_WEIGHTS[key] % 100))
    for key in order[:remainder]:
        counts[key] += 1
    return [key for key, count in counts.items() for _ in range(count)]


def history_checkpoint(label, rng):
    if label == "recent":
        return str(INIT)
    return HISTORY[rng.randrange(len(HISTORY))]


def actual_opponent(label):
    return "transformer" if label in ("history", "recent") else label


def schedule_job(index, label, rng, arena):
    opponent = actual_opponent(label)
    if label == "openshen":
        decks = arena.pair(rng)
    elif label == "expert":
        decks = plan_decks(rng, arena, "expert", index)
    else:
        decks = plan_decks(rng, arena, opponent, index)
    seat = index & 1
    rival = history_checkpoint(label, rng) if label in ("history", "recent") else None
    return dict(
        index=index,
        seed=DEFAULT_SEED + index,
        label=label,
        opponent=opponent,
        seat=seat,
        learner=str(INIT),
        rival=rival,
        decks=decks,
    )


def play(job):
    """Run one fixed job.  Retryable simulator errors are returned to parent."""
    index = job["index"]
    seed = job["seed"]
    seat = job["seat"]
    names, decks = __import__("nextgen.ppo_suite", fromlist=["seats"]).seats(
        seed, job["opponent"], seat, *job["decks"]
    )
    try:
        # A temporary output path is required by match even in headless mode.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            preparation = []
            report, record = match(
                names, decks, seed, Path(tmp) / "match",
                checkpoint=job["learner"], headless=True, no_shuffle=True,
                learner=None if job["label"]=="current" else seat, rival=job["rival"], preview_labels=True,
                selfplay=job["label"]=="current", preparation_out=preparation,
            )
    except RuntimeError as error:
        message = retryable_engine_error(error)
        if message:
            return dict(index=index, engine_error=True, error=message[:400], seed=seed)
        raise
    require(report["agents"][seat] == "transformer", "learner seat mismatch")
    require(report["decks"][seat] == decks[seat]["id"], "learner deck mismatch")
    outcome = .5 if report["winner"] is None else float(report["winner"] == seat)
    actions = []
    from .horizons import targets
    # Calculate horizons on ordinary actions before inserting preparation choices.
    detailed = any(r["provenance"]["seat"] == seat for r in preparation)
    ordered = list(zip(record, targets(record, complete=True, detailed=detailed), strict=True))
    for choice in reversed(preparation):
        ordered.insert(choice["provenance"]["before_step"], (choice, {}))
    for row, label in ordered:
        meta = row.pop("provenance")
        if meta["seat"] != seat or meta["method"] == "forced":
            continue
        require("old_logp" in meta, "missing full-policy behavior probability")
        row.pop("settlement31", None)
        row["old_logp"] = meta["old_logp"]
        row["sampling_top_p"] = meta.get("sampling_top_p")
        row["outcome"] = outcome
        row["horizons_v2" if detailed else "horizons_v1"] = label
        actions.append(row)
    require(actions, "empty learner trajectory")
    return dict(
        index=index, seed=seed, retry=job.get("retry", 0), label=job["label"],
        opponent=job["opponent"], seat=seat, agents=report["agents"],
        decks=report["decks"], winner=report["winner"], outcome=outcome,
        rounds=report["rounds"], steps=report["steps"], actions=actions,
    )


def write_compressed(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    temporary.write_bytes(zlib.compress(payload, 1))
    temporary.replace(path)


def read_compressed(path):
    return json.loads(zlib.decompress(path.read_bytes()))


def run(args):
    require(args.total > 0 and args.workers > 0, "invalid collection size")
    require(INIT.is_file(), f"missing V2 checkpoint: {INIT}")
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.out / "games"
    data.mkdir(exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = dict(
        version=1, total=args.total, seed=DEFAULT_SEED,
        checkpoint="runs/v2-joint-01/best.pt",
        checkpoint_sha256=sha256(INIT.read_bytes()).hexdigest(),
        rules=RULES, sampling_top_p=1.0, preview_labels=True,
        pool=POOL_WEIGHTS, history=list(HISTORY),
        fields="visible decision rows, old_logp, outcome, preview_v1",
        updates="none during collection",
    )
    if manifest_path.exists():
        require(json.loads(manifest_path.read_text("utf8")) == manifest,
                "collection manifest changed")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), "utf8")

    rng = random.Random(DEFAULT_SEED)
    labels = weighted_pool(args.total)
    rng.shuffle(labels)
    arena = DeckPool(args.pool)
    jobs = [schedule_job(i, labels[i], rng, arena) for i in range(args.total)]
    progress_path = args.out / "progress.json"
    done = {}
    for path in data.glob("*.json.z"):
        try:
            row = read_compressed(path)
            done[int(path.stem.split(".", 1)[0])] = row
        except Exception:
            path.unlink(missing_ok=True)
    pending = [job for job in jobs if job["index"] not in done]
    started = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        while pending:
            futures = {pool.submit(play, job): job for job in pending[:args.workers * 2]}
            pending = pending[len(futures):]
            for future in as_completed(futures):
                job = futures[future]
                row = future.result()
                if row.get("engine_error"):
                    # Preserve the logical index while changing the state seed.
                    retry = job.get("retry", 0) + 1
                    require(retry <= 4, f"simulator failed repeatedly: {row}")
                    job = dict(job, retry=retry, seed=job["seed"] + 1000003)
                    pending.append(job)
                    continue
                path = data / f"{job['index']:05d}.json.z"
                write_compressed(path, row)
                done[job["index"]] = row
                if len(done) % 25 == 0 or len(done) == args.total:
                    summary = dict(done=len(done), total=args.total,
                                   elapsed=round(time.time() - started, 1),
                                   opponents=dict(Counter(r["label"] for r in done.values())),
                                   decisions=sum(len(r["actions"]) for r in done.values()))
                    progress_path.write_text(json.dumps(summary, indent=2), "utf8")
                    print(summary, flush=True)
    summary = dict(
        done=len(done), total=args.total,
        opponents=dict(Counter(r["label"] for r in done.values())),
        decisions=sum(len(r["actions"]) for r in done.values()),
        wins=dict(Counter(r["label"] for r in done.values() if r["outcome"] == 1)),
        seconds=round(time.time() - started, 1),
    )
    progress_path.write_text(json.dumps(summary, indent=2), "utf8")
    print("complete", summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--pool", type=Path, default=Path("data/arena/decks.jsonl"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
