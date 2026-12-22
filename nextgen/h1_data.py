"""Paired H1 preview corpus. Bot actions are never imitation targets."""
import json, random, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch
from .ppo_suite import match, arrange_cards, write_json, DeckPool, EXPERTS, DECKS

ROOT = Path("runs/h1-1000")
SEED = 7841250


def collect(i, names, decks, root=ROOT, split=None):
    torch.set_num_threads(1)
    path = root/f"{i}.z"
    meta = root/f"{i}.json"
    if meta.exists() and path.exists():
        return json.loads(meta.read_text())
    seed = SEED+i//2
    ordered = [arrange_cards(d,seed,s) for s,d in enumerate(decks)]
    report, rows = match(names, ordered, seed, root/f"tmp{i}", headless=True,
                         no_shuffle=True, preview_labels=True)
    samples = []
    for r in rows:
        if not any(y is not None for y in r.get("preview_v1", [])):
            continue
        for e in r["entities"]:
            if e["side"] == "opponent":
                assert e["kind"] != "hand_card"
                assert not any(k.startswith("dice_") and k!="dice_count" for k in e["features"])
        samples.append(r)
    assert samples
    path.write_bytes(zlib.compress(json.dumps(samples,ensure_ascii=False).encode(),1))
    report.update(rows=len(samples),split=split or ("train" if i<800 else "validation" if i<900 else "test"))
    write_json(meta,report)
    return report


def main():
    ROOT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    pool = DeckPool()
    seen = set()
    jobs = []
    with ProcessPoolExecutor(10) as workers:
        for p in range(500):
            rival = pool.pair(rng)[0]
            while rival["id"] in seen:
                rival = pool.pair(rng)[0]
            seen.add(rival["id"])
            decks = [DECKS[EXPERTS[p%6]],rival]
            names = ["expert",("dstcg","openshen","rule","dstcg","openshen")[p%5]]
            for s in range(2):
                jobs.append(workers.submit(collect,2*p+s,names[::1-2*s],decks[::1-2*s]))
        for n,f in enumerate(as_completed(jobs),1):
            f.result()
            if n%25==0:
                print(n,flush=True)
    write_json(ROOT/"games.json",[f.result() for f in jobs])


if __name__=="__main__":
    main()
