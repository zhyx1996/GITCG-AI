"""Parallel local demonstrations, with paired seat swaps and temporary samples."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import zlib
import torch
from agents.adapters import DECKS
from arena.match import match
from arena.pool import DeckPool
from baseline.baseline import ENGINE, RULES
from teacher.view import compact


def schedule(seed, pairs, agent_pool, expert_focus=False):
    rng = random.Random(seed)
    pool = DeckPool()
    presets = sorted(set(DECKS) - {"bench"})
    seen = set()
    for number in range(pairs):
        preset = DECKS[presets[number % len(presets)]]
        rival = pool.pair(rng)[0]
        while rival["id"] in seen:
            rival = pool.pair(rng)[0]
        seen.add(rival["id"])
        split = "train" if number < pairs*8//10 else "validation" if number < pairs*9//10 else "test"
        if expert_focus:
            cycle = number // len(presets)
            opponent = ("expert", "dstcg", "expert", "rule")[cycle % 4]
            if cycle % 4 == 0:
                offset = 1 + cycle // 4 % (len(presets) - 1)
                rival = DECKS[presets[(number + offset) % len(presets)]]
            elif cycle % 4 == 2:
                rival = preset
            yield split, ["expert", opponent], [preset, rival], seed + number
            yield split, [opponent, "expert"], [rival, preset], seed + number
            continue
        for reverse in (False, True):
            first, second = agent_pool[number % len(agent_pool)], agent_pool[(number // len(agent_pool) + 1) % len(agent_pool)]
            names = [first, second]
            decks = []
            for agent, fallback in zip(names, (preset, rival), strict=True):
                if agent == "bench":
                    decks.append(DECKS["bench"])
                elif agent == "expert":
                    decks.append(preset)
                else:
                    decks.append(fallback)
            if reverse:
                names.reverse()
                decks.reverse()
            yield split, names, decks, seed+number


def generate(job):
    path, (split, names, decks, seed) = job
    torch.set_num_threads(1)
    last_error = None
    for attempt in range(3):
        try:
            with TemporaryDirectory() as tmp:
                report, rows = match(names, decks, seed + attempt * 100000, Path(tmp)/"game", headless=True)
            break
        except RuntimeError as error:
            last_error = error
            if "invalid int32: NaN" not in str(error) or attempt == 2:
                raise
    else:
        raise last_error
    examples = []
    for row in rows:
        meta = row.pop("provenance")
        if len(row["legal_actions"]) == 1 or "fallback" in meta["method"]:
            continue
        row.pop("own_modifiers", None)
        row["teacher_agent"] = meta["agent"]
        row["teacher_method"] = meta["method"]
        row["outcome"] = .5 if report["winner"] is None else float(meta["seat"] == report["winner"])
        examples.append(row)
    path.write_bytes(zlib.compress(compact(examples).encode(), 1))
    return dict(split=split, file=path.name, rows=len(examples), retries=attempt, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=8150)
    parser.add_argument("--expert-focus", action="store_true", help="override agents with expert cross-deck, DSTCG, mirror and rule rotation")
    parser.add_argument("--agents", default="expert,dstcg",
                        help="comma-separated local agents: rule,expert,dstcg,bench")
    args = parser.parse_args()
    if not 10 <= args.pairs <= 1000:
        parser.error("use 10 to 1000 deck pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    agent_pool = [item.strip() for item in args.agents.split(",") if item.strip()]
    allowed = {"rule", "expert", "dstcg", "bench"}
    if len(agent_pool) < 2 or any(item not in allowed for item in agent_pool):
        parser.error("--agents must contain at least two of rule,expert,dstcg,bench")
    jobs = [(args.out/f"{i}.z", game)
            for i,game in enumerate(schedule(args.seed,args.pairs,agent_pool,args.expert_focus))]
    games = []
    with ProcessPoolExecutor(args.workers) as pool:
        for report in pool.map(generate, jobs):
            games.append(report)
            if len(games)%25 == 0:
                print(len(games),sum(g['rows'] for g in games),flush=True)
    (args.out/"games.json").write_text(compact(dict(seed=args.seed,engine=ENGINE,rules=RULES,games=games)), "utf8")


if __name__ == "__main__":
    main()
