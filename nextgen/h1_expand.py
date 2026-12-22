"""Extend the pilot with 4500 more matched seat pairs, preserving split membership."""
import json
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from .h1_data import ROOT as PILOT, SEED, collect, DeckPool, DECKS, EXPERTS, write_json

ROOT = Path("runs/h1-10000")


def schedule():
    old = json.loads((PILOT/"games.json").read_bytes())
    assert len(old)==1000
    used = {r["decks"][1] for r in old[::2]}
    pool = DeckPool()
    extra = [r for team in pool.teams.values() for r in team if r["id"] not in used]
    rng = random.Random(SEED+500)
    rng.shuffle(extra)
    assert len(extra)>=900
    train = extra[900:]
    repeated = rng.sample(train,3600-len(train))
    rng.shuffle(train)
    train += repeated
    for p,rival in enumerate(train+extra[:900],500):
        split = "train" if p<4100 else "validation" if p<4550 else "test"
        decks = [DECKS[EXPERTS[p%6]],rival]
        names = ["expert",("dstcg","openshen","rule","dstcg","openshen")[p%5]]
        for s in range(2):
            yield 2*p+s,names[::1-2*s],decks[::1-2*s],ROOT,split


def main():
    ROOT.mkdir(exist_ok=True)
    for i in range(1000):
        for suffix in ("json","z"):
            path = ROOT/f"{i}.{suffix}"
            if not path.exists():
                shutil.copyfile(PILOT/path.name,path)
    with ProcessPoolExecutor(10) as pool:
        jobs = [pool.submit(collect,*args) for args in schedule()]
        for n,f in enumerate(as_completed(jobs),1001):
            f.result()
            if n%50==0:
                print(n,flush=True)
    games = [json.loads((ROOT/f"{i}.json").read_bytes()) for i in range(10000)]
    splits = {}
    for a,b in zip(games[::2],games[1::2],strict=True):
        assert a["seed"]==b["seed"] and a["decks"]==b["decks"][::-1]
        assert splits.setdefault(a["decks"][1],a["split"])==a["split"]==b["split"]
    write_json(ROOT/"games.json",games)


if __name__=="__main__":
    main()
