"""Small local imitation experiment. Only metrics and the best CPU weights persist."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from agents.adapters import DECKS, EXPERT_DECKS
from arena.match import match
from arena.pool import DeckPool
from baseline.baseline import ENGINE, RULES
from .catalog import Catalog
from .features import batch
from .policy import Policy, losses


def collect(seed):
    pool = DeckPool()
    rng = random.Random(seed)
    presets = sorted(EXPERT_DECKS)
    splits = {"train": [], "validation": [], "test": []}
    seen, games = set(), []
    for number in range(12):
        preset = DECKS[presets[number % len(presets)]]
        rival = pool.pair(rng)[0]
        while rival["id"] in seen:
            rival = pool.pair(rng)[0]
        seen.add(rival["id"])
        split = "train" if number < 8 else "validation" if number < 10 else "test"
        for reverse in (False, True):
            names, decks = ["expert", "dstcg"], [preset, rival]
            if reverse:
                names.reverse()
                decks.reverse()
            with TemporaryDirectory() as temp:
                folder = Path(temp)/"match"
                report = match(names, decks, seed+number, folder)
                games.append(dict(split=split, **report))
                for line in (folder/"decisions.jsonl").read_bytes().splitlines():
                    row = json.loads(line)
                    meta = row.pop("provenance")
                    if len(row["legal_actions"]) < 2 or "fallback" in meta["method"]:
                        continue
                    row["outcome"] = .5 if report["winner"] is None else float(report["winner"] == meta["seat"])
                    row["imitation_weight"] = 1.
                    splits[split].append(row)
        print(split, number+1, len(splits[split]), flush=True)
    return splits, games


def epoch(model, rows, catalog, optimizer=None):
    model.train(optimizer is not None)
    metrics = Counter()
    for start in range(0, len(rows), 32):
        group = rows[start:start+32]
        inputs = batch(group, catalog)
        with torch.set_grad_enabled(model.training):
            output = model(**inputs)
            result = losses(output, group)
            if not torch.isfinite(result["total"]):
                raise ValueError("nonfinite loss")
            if model.training:
                optimizer.zero_grad(set_to_none=True)
                result["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        scores = output[0].detach()
        labels = torch.tensor([row["chosen"] for row in group])
        hits = scores.topk(min(3, scores.size(1))).indices == labels[:, None]
        metrics["top1"] += hits[:, 0].sum().item()
        metrics["top3"] += hits.any(1).sum().item()
        metrics["nll"] += result["imitation"].item()*len(group)
        metrics["uniform"] += inputs["act_keep"].sum(1).float().reciprocal().sum().item()
    return {key: round(value/len(rows), 5) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7341)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    splits, games = collect(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model, catalog = Policy(), Catalog()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    checkpoint = args.out/"best.pt"
    info = dict(seed=args.seed, engine=ENGINE, rules=RULES, games=games,
                rows={k:len(v) for k,v in splits.items()}, epochs=[],
                before=epoch(model, splits["test"], catalog))
    best = float("inf")
    for step in range(1, 6):
        rng.shuffle(splits["train"])
        train = epoch(model, splits["train"], catalog, optimizer)
        val = epoch(model, splits["validation"], catalog)
        info["epochs"].append(dict(train=train, validation=val))
        print(step, train, val, flush=True)
        if val["nll"] < best:
            best = val["nll"]
            info["best_epoch"] = step
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    info["after"] = epoch(model, splits["test"], catalog)
    print(info["before"], info["after"], flush=True)
    report = args.out/"metrics.json"
    report.write_text(json.dumps(info, indent=2), "utf8")
    info["arena"] = []
    for opponent in ("rule", "dstcg"):
        for seat in (0, 1):
            for weights in (None, checkpoint):
                names = [opponent, opponent]
                names[seat] = "transformer"
                with TemporaryDirectory() as temp:
                    result = match(names, [DECKS["bench"]]*2, args.seed, Path(temp)/"game", checkpoint=weights)
                info["arena"].append(dict(trained=weights is not None, **result))
                print(names, bool(weights), result["winner"], flush=True)
                report.write_text(json.dumps(info, indent=2), "utf8")


if __name__ == "__main__":
    main()
