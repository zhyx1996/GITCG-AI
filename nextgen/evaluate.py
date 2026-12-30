"""Compare two checkpoints in headless seat-swapped matches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from agents.adapters import DECKS, EXPERT_DECKS
from arena.match import match


ENGINE_RETRY_OFFSET = 1000003
ENGINE_RETRY_LIMIT = 4


def shuffled_deck(name, seed, seat):
    """Return an ordinary deck with a stable, seed-derived card permutation."""
    deck = dict(DECKS[name])
    cards = deck["cards"]
    order = sorted(range(len(cards)), key=lambda index: sha256(
        f"{seed}:{seat}:{index}:{cards[index]}".encode()).digest())
    deck["cards"] = [cards[index] for index in order]
    return deck


def play(job):
    label, checkpoint, opponent, seat, deck, base_seed, retry = job
    seed = base_seed + retry * ENGINE_RETRY_OFFSET
    names = [opponent, opponent]
    names[seat] = "transformer"
    decks = [shuffled_deck(deck, seed, player) for player in (0, 1)]
    context = dict(label=label, opponent=opponent, seat=seat,
                   deck=deck, base_seed=base_seed, effective_seed=seed)
    try:
        with TemporaryDirectory() as tmp:
            result, rows = match(names, decks, seed, Path(tmp)/"game",
                                 checkpoint=checkpoint, headless=True, no_shuffle=True)
    except RuntimeError as error:
        if "invalid int32: NaN" in str(error):
            return dict(status="engine_error", retry=retry, **context)
        raise RuntimeError(f"evaluation failed {context}: {error}") from error
    actions = Counter(r["legal_actions"][r["chosen"]]["verb"] for r in rows
                      if r["provenance"]["seat"] == seat and len(r["legal_actions"]) > 1)
    return dict(label=label, opponent=opponent, seat=seat, deck=deck,
                won=result["winner"]==seat, base_seed=base_seed,
                engine_retry=retry, actions=actions, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("selected", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intermediate",type=Path,nargs="*",default=[])
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--seed",type=int,default=35100)
    args = parser.parse_args()
    models = [("previous",args.previous),("selected",args.selected)]
    models.extend((path.parent.name,path) for path in args.intermediate)
    if len(set(label for label,_ in models))!=len(models) or args.repeats<1:
        parser.error("use distinct model directories and positive repeats")
    jobs = []
    for opponent in ("rule", "dstcg", "expert"):
        allowed = sorted(EXPERT_DECKS if opponent == "expert" else DECKS)
        for repeat in range(args.repeats):
            for number, deck in enumerate(allowed):
                seed = args.seed + number + repeat * len(DECKS)
                for seat in (0, 1):
                    for label, path in models:
                        jobs.append((label, path, opponent, seat, deck, seed, 0))
    with ProcessPoolExecutor(5, max_tasks_per_child=1) as pool:
        results, pending = [], jobs
        for attempt in range(ENGINE_RETRY_LIMIT + 1):
            batch = list(pool.map(play, pending))
            failed = {(row["opponent"], row["seat"], row["deck"], row["base_seed"])
                      for row in batch if row.get("status") == "engine_error"}
            results.extend(row for row in batch
                           if (row["opponent"], row["seat"], row["deck"], row["base_seed"]) not in failed)
            if not failed:
                pending = []
                break
            if attempt == ENGINE_RETRY_LIMIT:
                raise RuntimeError(f"engine errors remained after {attempt + 1} paired seeds: "
                                   f"{sorted(failed)}")
            # Any engine failure invalidates that seed for every compared model.
            # Re-run the whole case on one new seed so the comparison stays paired.
            pending = [(*job[:-1], attempt + 1) for job in jobs
                       if (job[2], job[3], job[4], job[5]) in failed]
    args.out.write_text(json.dumps(results, indent=2),"utf8")
    for label,_ in models:
        for opponent in ("rule", "dstcg", "expert"):
            subset = [r for r in results if r["label"]==label and r["opponent"]==opponent]
            print(label, opponent, sum(r["won"] for r in subset), len(subset))


if __name__ == "__main__":
    main()
