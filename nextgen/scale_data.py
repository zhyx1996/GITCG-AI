"""Matched 5000-game local imitation experiment."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from .local_data import generate, schedule, ENGINE, RULES
from .ppo_suite import write_json, arrange_cards, require

ROOT = Path("runs/scale5000-v1")
DATA = ROOT/"samples"
SEED = 18150


def pair(i, game):
    split, _, decks, seed = game
    marker = DATA/f"{i}.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if all((DATA/r["file"]).is_file() for r in saved):
            return saved
    agents = ["expert","dstcg"]
    rows = []
    for seat in range(2):
        names = agents[::-1] if seat else agents
        ordered = decks[::-1] if seat else decks
        row = generate((DATA/f"{2*i+seat}.z",(split,names,ordered,seed)))
        require(row["agents"][seat]=="expert" and row["decks"][seat]==decks[0]["id"]
                and row["decks"][1-seat]==decks[1]["id"],"teacher mismatch")
        rows.append(row)
    write_json(marker,rows)
    return rows


def collect():
    DATA.mkdir(parents=True,exist_ok=True)
    games = list(schedule(SEED,2500,["expert","dstcg"]))
    # schedule alternates agent identities. Always bind the preset to expert.
    from agents.adapters import DECKS, EXPERT_DECKS
    from arena.pool import DeckPool
    import random
    pool = DeckPool()
    rng = random.Random(SEED)
    seen = set()
    tasks = []
    for i, (split,_,_,seed) in enumerate(games[::2]):
        rival = pool.pair(rng)[0]
        while rival["id"] in seen:
            rival = pool.pair(rng)[0]
        seen.add(rival["id"])
        preset = DECKS[sorted(EXPERT_DECKS)[i % len(EXPERT_DECKS)]]
        tasks.append((split,None,[preset,rival],seed))
    with ProcessPoolExecutor(14) as workers:
        futures = [workers.submit(pair,i,g) for i,g in enumerate(tasks)]
        count = 0
        for j,f in enumerate(as_completed(futures),1):
            count += sum(r["rows"] for r in f.result())
            if j%10==0:
                print(j*2,count,flush=True)
    results = [r for f in futures for r in f.result()]
    write_json(DATA/"games.json",dict(seed=SEED,engine=ENGINE,rules=RULES,games=results))


if __name__=="__main__":
    collect()
