"""Paired, same-policy deck screening. Training data only, no held-out scores."""
import json
import random
from collections import defaultdict
from statistics import mean

from .ppo_suite import write_json

# Order within the frozen original seven, with fallback if a reference retires.
PRIORITY = (3, 6, 4, 2, 0, 1, 5)
WINDOW = 16


def retired_before(root, n):
    boundary = n//(2*WINDOW)*(2*WINDOW)
    if not boundary:
        return set()
    return set(json.loads((root/"league"/f"review-{boundary:02}.json").read_bytes())["retired"])


def pairs(n, seed, decks, retired):
    active = [d for d in decks if d["id"] not in retired]
    refs = [decks[i] for i in PRIORITY if decks[i]["id"] not in retired][:4]
    if len(refs) != 4:
        raise ValueError("insufficient reference decks")
    cycle = [(d,r) for d in active for r in refs if d["id"] != r["id"]]
    rng = random.Random(seed+100000+n//2)
    rng.shuffle(cycle)
    # A two-batch block covers every pairing. Fill remaining slots after retirements.
    block = cycle[n%2::2]
    # At most four pairs per learner per batch (the smallest quota is eight games).
    while len(block)<32:
        d = rng.choice([x for x in active if sum(a==x for a,_ in block)<4])
        block.append((d,rng.choice([r for r in refs if r!=d])))
    return block


def summarize(records):
    pairs = defaultdict(dict)
    expert = defaultdict(list)
    for row in records:
        seat = row["seat"]
        deck, opponent = row["decks"][seat], row["decks"][1-seat]
        if row["label"] == "expert":
            expert[deck].append(row["outcome"])
        elif row["label"] == "current":
            key = (deck,opponent,row["seed"])
            if seat in pairs[key]:
                raise ValueError("duplicate seat in self-play pair")
            pairs[key][seat] = row["outcome"]
    results = defaultdict(lambda: defaultdict(list))
    for (deck,opponent,_), seats in pairs.items():
        # Retries may use a different seed. Never pair unrelated games.
        if set(seats)=={0,1}:
            results[deck][opponent].append(mean(seats.values()))
    return {deck:dict(pairs=sum(map(len,opponents.values())),
                      score=mean(mean(v) for v in opponents.values()),
                      matchups={key:dict(pairs=len(v),score=mean(v)) for key,v in opponents.items()},
                      expert_games=len(expert[deck]),expert_score=mean(expert[deck]) if expert[deck] else None)
            for deck,opponents in results.items()}


def review(first, second, retired, eligible=frozenset()):
    candidates = {}
    for deck in sorted(first.keys() & second.keys()):
        a,b = first[deck],second[deck]
        if min(a["pairs"],b["pairs"])<24 or max(a["score"],b["score"])>=.30:
            continue
        if min(a["expert_games"],b["expert_games"])<24 or max(a["expert_score"],b["expert_score"])>=.40:
            continue
        opponents = a["matchups"].keys() & b["matchups"].keys()
        if len(opponents)<3 or any(min(w["matchups"][o]["pairs"] for w in (a,b))<6 for o in opponents):
            continue
        # Require broad weakness, not a single counter matchup.
        if sum(max(a["matchups"][o]["score"],b["matchups"][o]["score"])<.4
               for o in opponents) < 3:
            continue
        candidates[deck] = mean([a["score"],b["score"]])
    removed = sorted((k for k in candidates if k in eligible and k not in retired),key=candidates.get)
    return dict(removed=removed,retired=sorted(set(retired).intersection(eligible).union(removed)),candidates=candidates)


def carry_review(parent, summary, eligible):
    folder = parent / "league"
    first = json.loads((folder / "window-16.json").read_bytes())
    previous = folder / "review-16.json"
    retired = json.loads(previous.read_bytes())["retired"] if previous.exists() else []
    return review(first, summary, retired, eligible)


def record(root, n, games, eligible=frozenset(), *, parent=None):
    folder = root/"league"
    folder.mkdir(exist_ok=True)
    rows = [{k:g[k] for k in ("seat","decks","label","seed","outcome")}
            for g in games if g["label"] in ("current","expert")]
    write_json(folder/f"batch-{n:02}.json",rows)
    if n%WINDOW:
        return
    summary = summarize(row for i in range(n-WINDOW+1,n+1)
                        for row in json.loads((folder/f"batch-{i:02}.json").read_bytes()))
    write_json(folder/f"window-{n:02}.json",summary)
    if n == WINDOW and parent is not None:
        decision = carry_review(parent, summary, eligible)
        write_json(folder/"review-16.json", decision)
        print("cross-run deck review", decision, flush=True)
    if n%(2*WINDOW)==0:
        first = json.loads((folder/f"window-{n-WINDOW:02}.json").read_bytes())
        decision = review(first,summary,retired_before(root,n-1),eligible)
        write_json(folder/f"review-{n:02}.json",decision)
        print("training deck review",n,decision,flush=True)
