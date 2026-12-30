"""Fixed training mixture for V3.2. Keep the seven-deck evaluation roster separate."""
import json
import random
from pathlib import Path

from agents.adapters import SELECTABLE_DECKS
from .ppo_suite import DECKS, EXPERTS, choose_deck

COUNTS = dict(current=64, recent=32, history=32, expert=96, openshen=16, dstcg=16)
HISTORY = ("runs/v3-online-full01/last.pt","runs/v2-multi-01/last.pt",
           "runs/v2-kaveh-02/last.pt")
WARMUP = (.25,.5,.75,1.)


B_COUNTS = dict(current=76, recent=52, history=64, expert=64)
B_HISTORY = (*HISTORY, "runs/v32-online-01/last.pt")
STRONG_COUNTS = dict(current=64, recent=48, history=48, expert=96)


def roster(multi):
    videos = json.loads(Path("data/arena/creators/bilibili-30888506.json").read_bytes())["decks"]
    videos = [d for d in videos if len(d["cards"]) == 30]
    extras = [SELECTABLE_DECKS[k] for k in ("mona_eula","mona_lanyan","mona_rosaria","kaveh_single")]
    decks = [*multi, SELECTABLE_DECKS["kaveh"], *videos, *extras]
    keys = {tuple(sorted(d["characters"])+sorted(d["cards"])) for d in decks}
    if len(decks)!=17 or len(keys)!=17 or any(len(d["characters"])!=3 or len(d["cards"])!=30 for d in decks):
        raise ValueError("V3.2 requires 17 distinct 3+30 decks")
    return [{k:d[k] for k in ("id","characters","cards")} for d in decks]


def legacy_pool(arena, decks):
    # Only pre-7.x tournament entries; curated aliases are protected too.
    def key(d):
        return tuple(sorted(d.get("characters",[]))),tuple(sorted(d.get("cards",[])))
    protected = {key(d) for d in decks}
    ids = {d["id"] for d in decks}
    return {d["id"]: {k:d[k] for k in ("id","characters","cards")}
            for team in arena.teams.values() for d in team
            if d.get("latest","").split(".")[0] in {"3","4","5","6"}
            and d.get("refs") and d["id"] not in ids and key(d) not in protected}


def schedule(n, arena, weights, seed, decks, retired=frozenset(), *, strong=False, stage_b=False):
    from .deck_league import pairs, PRIORITY
    legacy = legacy_pool(arena,decks)
    retired = set(retired).intersection(legacy)
    order = sorted(legacy)
    random.Random(seed).shuffle(order)
    offset = (n//32)*2
    probe = [legacy[k] for k in order[offset:offset+2] if k not in retired]
    rng = random.Random(seed+n)
    # Keep each opponent family balanced by seat.
    counts = B_COUNTS if stage_b else STRONG_COUNTS if strong else COUNTS
    half = [k for k,count in counts.items() for _ in range(count//2)]
    half = [k for k in half if k!="current"]
    left, right = list(half), list(half)
    rng.shuffle(left)
    rng.shuffle(right)
    labels = [k for pair in zip(left,right) for k in pair]
    own = decks[:7]*18 + decks[7:13]*11 + decks[13:]*8
    active = decks
    blocked = {tuple(sorted(d["characters"])+sorted(d["cards"])) for d in (legacy[k] for k in retired)}
    def random_deck():
        for _ in range(100):
            d = choose_deck(rng,arena,"arena",None)
            if tuple(sorted(d["characters"])+sorted(d["cards"])) not in blocked:
                return d
        raise RuntimeError("no eligible random decks")

    for j,(deck,other) in enumerate(pairs(n,seed,decks,set())):
        if j < 2*len(probe):
            deck = probe[j//2]
            other = decks[PRIORITY[2*(n%2)+j%2]]
        else:
            own.remove(deck)
            own.remove(deck)
        pair_index = n*256 + 2*j
        for seat in (0,1):
            yield dict(index=pair_index+seat,seed=seed+pair_index,label="current",
                       opponent="transformer",seat=seat,learner=str(weights(n)),
                       rival=None,decks=[dict(deck),dict(other)])
    if stage_b:
        # Complete six extra seat-swapped pairs without exceeding deck quotas.
        for j in range(32, counts["current"]//2):
            deck = rng.choice([d for d in decks if own.count(d)>=2])
            own.remove(deck)
            own.remove(deck)
            other = rng.choice([d for d in decks if d != deck])
            index = n*256 + 2*j
            for seat in (0,1):
                yield dict(index=index+seat,seed=seed+index,label="current",
                           opponent="transformer",seat=seat,learner=str(weights(n)),
                           rival=None,decks=[dict(deck),dict(other)])
    own += [random_deck() for _ in range(len(labels)-len(own)-2*len(probe))]
    rng.shuffle(own)
    # Reserve two expert games per probe per batch, one per seat.
    reserved = []
    for seat in (0,1):
        for i,d in zip((i for i,label in enumerate(labels) if i%2==seat and label=="expert"),probe):
            reserved.append((i,d))
    for i,d in sorted(reserved):
        own.insert(i,d)
    experts = list(EXPERTS)*16
    rng.shuffle(experts)
    for i,(label,deck) in enumerate(zip(labels,own,strict=True)):
        rival = None
        opponent = label
        if label in ("recent","history"):
            opponent = "transformer"
            if label == "history":
                rival = rng.choice(B_HISTORY if stage_b else HISTORY)
            elif label == "recent":
                rival = str(weights(rng.randrange(max(0,n-4),n))) if n else HISTORY[0]
            other = rng.choice(active)
        elif label == "openshen":
            other = random_deck()
        else:
            other = DECKS[experts.pop() if label=="expert" else rng.choice(EXPERTS)]
        index = n*256+counts["current"]+i
        yield dict(index=index,seed=seed+index,label=label,opponent=opponent,
                   seat=i%2,learner=str(weights(n)),rival=rival,decks=[dict(deck),dict(other)])


def warmup(optimizer, n):
    # Absolute targets, so resuming never compounds warmup or resets KL reductions.
    for group in optimizer.param_groups:
        base = group.setdefault("warmup_base",group["lr"])
        group["lr"] = max(1e-6,base * WARMUP[min(n,len(WARMUP)-1)])


C1_COUNTS = dict(current=102, history=64, expert=64, dstcg=26)


def focus_pool(decks):
    lookup = {d["id"]: d for d in decks}
    return [(lookup[key] if key in lookup else DECKS[key], count) for key, count in (
        ("bili-30888506-linea-dragon", 72), ("333dc672100bf90f", 30),
        ("kaveh", 38), ("moonbloom", 32), ("raiden", 16), ("iansan", 16),
        ("a470f8edfe2d70fd", 14), ("a2241df270b296e8", 14),
        ("bili-30888506-flins", 12), ("bili-30888506-varka-1", 12))]


def focus_jobs(n, weights, seed, decks, *, rotate=False):
    rng = random.Random(seed+n)
    pool = focus_pool(decks)
    own = [d for d, count in pool for _ in range(count//2)]
    rng.shuffle(own)
    labels = [k for k, count in C1_COUNTS.items() for _ in range(count//2)]
    rng.shuffle(labels)
    # Two historical opponents per batch, equal quotas and mirrored seats.
    rotation = [B_HISTORY[(2*n+i%2)%len(B_HISTORY)] for i in range(C1_COUNTS["history"]//2)]
    for j, (label, deck) in enumerate(zip(labels, own, strict=True)):
        rival = None
        opponent = label
        if label in ("current", "history"):
            opponent = "transformer"
            if label == "history":
                rival = rng.choice(B_HISTORY)
                if rotate:
                    rival = rotation.pop()
            options = [d for d, _ in pool if d["id"] != deck["id"]]
            other = rng.choice(options + [d for d in options if d["id"] == "kaveh"]*4)
        else:
            other = DECKS[rng.choice(EXPERTS)]
        index = n*256 + 2*j
        for seat in (0, 1):
            yield dict(index=index+seat, seed=seed+index, label=label, opponent=opponent,
                       seat=seat, learner=str(weights(n)), rival=rival, decks=[dict(deck), dict(other)])
