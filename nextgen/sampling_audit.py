"""Seat-paired sampling comparison. Run with GITCG_RULES=v7.3.0."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from agents.adapters import SELECTABLE_DECKS
from arena.match import match, RULES
from .ppo_suite import DECKS, EXPERTS, seats
from .rollout_pool import rollout_pool


def evaluate(job):
    seed, seat, deck, rival, checkpoint, top_p = job
    names, decks = seats(seed, "expert", seat, deck, rival)
    with TemporaryDirectory() as tmp:
        result, rows = match(names, decks, seed, Path(tmp)/"m", checkpoint=checkpoint,
                             headless=True, no_shuffle=True, eval_top_p=top_p)
    observed = {r["provenance"]["sampling_top_p"] for r in rows
                if r["provenance"]["seat"] == seat and "sampling_top_p" in r["provenance"]}
    if observed != {top_p}:
        raise RuntimeError(f"unexpected sampling settings {observed}")
    return dict(seed=seed, seat=seat, deck=deck["id"], rival=rival["id"],
                top_p=top_p, win=int(result["winner"]==seat), rounds=result["rounds"])


def summarize(rows):
    """Pair methods within each game and bootstrap both seats as one seed."""
    import random
    groups = {}
    for row in rows:
        key = (row["seed"],row["deck"],row["rival"])
        games = groups.setdefault(key,{})
        arm = row["seat"],row["top_p"]
        if arm in games:
            raise ValueError("duplicate seat or sampling arm")
        games[arm] = row["win"]
    if not groups or any(len(group)!=6 for group in groups.values()):
        raise ValueError("missing paired games")
    rng = random.Random(231456700)
    result = {}
    for p in (.5,.8,1.):
        diffs = [sum(g[s,p]-g[s,.8] for s in (0,1))/2 for g in groups.values()]
        boot = sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(5000))
        result[p] = dict(wins=sum(g[s,p] for g in groups.values() for s in (0,1)),
                         games=2*len(groups),delta=sum(diffs)/len(diffs),
                         ci95=[boot[125],boot[4874]])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--base", type=int, default=231456700)
    args = parser.parse_args()
    if RULES != "v7.3.0":
        raise ValueError("set GITCG_RULES=v7.3.0")
    roster = json.loads(Path("runs/kaveh-check-02/selected.json").read_bytes())
    roster.append(SELECTABLE_DECKS["kaveh"])
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    jobs = [(args.base+i*len(EXPERTS)+j, seat, deck, DECKS[opponent], str(args.checkpoint), p)
            for j,opponent in enumerate(EXPERTS) for i,deck in enumerate(roster)
            for seat in (0,1) for p in (.8,.5,1.)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    results = []
    with args.output.open("x",encoding="utf8") as out, rollout_pool(args.workers,None,limit=8) as pool:
        for i,row in enumerate(pool.map(evaluate,jobs),1):
            results.append(row)
            print(json.dumps(dict(row,sha=digest)),file=out,flush=True)
            if i%42==0:
                print(i,len(jobs),flush=True)
    print(json.dumps(summarize(results),indent=2))


if __name__ == "__main__":
    main()
