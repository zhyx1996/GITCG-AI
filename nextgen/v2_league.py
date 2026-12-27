"""V2 league: 128 paired matchups per rollout, fresh frozen learner each batch."""
import random
from .ppo_suite import EXPERTS, DECKS

PAIRS = dict(current=48, recent=24, history=24, expert=20, openshen=8, dstcg=4)


def schedule(n, arena, weights, seed, roster, extra, history):
    from agents.adapters import SELECTABLE_DECKS
    rng = random.Random(seed+n)
    core = [*roster, SELECTABLE_DECKS["kaveh"]]
    labels = [key for key,count in PAIRS.items() for _ in range(count)]
    rng.shuffle(labels)
    learners = roster * 9 + rng.sample(roster,2) + [core[-1]]*16
    learners += [rng.choice(extra) for _ in range(32)]
    learners += [arena.pair(rng)[0] for _ in range(24)]
    rng.shuffle(learners)
    experts = iter([EXPERTS[(n*20+i)%len(EXPERTS)] for i in range(20)])
    mirrors = 12
    for i,(label,deck) in enumerate(zip(labels,learners,strict=True)):
        rival = None
        if label == "expert":
            other = DECKS[next(experts)]
        elif label == "current" and mirrors:
            other = deck
            mirrors -= 1
        elif rng.random() < .25:
            other = arena.pair(rng)[0]
        else:
            other = rng.choice([d for d in core+extra if d["id"]!=deck["id"]])
        if label == "current":
            rival = str(weights(n))
        elif label == "recent":
            rival = str(weights(rng.randrange(max(0,n-8),n))) if n else str(weights(0))
        elif label == "history":
            rival = rng.choice(history)
        for seat in (0,1):
            yield dict(index=n*256+2*i+seat,seed=seed+n*128+i,label=label,seat=seat,
                       opponent="transformer" if rival else label,learner=str(weights(n)),
                       rival=rival,decks=[dict(deck),dict(other)])
