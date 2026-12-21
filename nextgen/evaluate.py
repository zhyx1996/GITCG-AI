"""Compare two checkpoints in headless seat-swapped matches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from agents.adapters import DECKS
from arena.match import match


def play(job):
    label, checkpoint, opponent, seat, deck, seed = job
    names = [opponent, opponent]
    names[seat] = "transformer"
    for attempt in range(3):
        try:
            with TemporaryDirectory() as tmp:
                result, _ = match(names, [DECKS[deck]]*2, seed, Path(tmp)/"game",
                                  checkpoint=checkpoint, headless=True)
            return dict(label=label, opponent=opponent, won=result["winner"]==seat,
                        invalid_int_retries=attempt, **result)
        except RuntimeError as error:
            if "invalid int32: NaN" not in str(error) or attempt == 2:
                raise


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
        allowed = sorted(set(DECKS) - {"bench"} if opponent == "expert" else DECKS)
        for repeat in range(args.repeats):
            for number, deck in enumerate(allowed):
                seed = args.seed + number + repeat * len(DECKS)
                for seat in (0, 1):
                    for label, path in models:
                        jobs.append((label, path, opponent, seat, deck, seed))
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(play,jobs))
    args.out.write_text(json.dumps(results, indent=2),"utf8")
    for label,_ in models:
        for opponent in ("rule", "dstcg", "expert"):
            subset = [r for r in results if r["label"]==label and r["opponent"]==opponent]
            print(label, opponent, sum(r["won"] for r in subset), len(subset))


if __name__ == "__main__":
    main()
