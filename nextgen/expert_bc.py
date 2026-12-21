"""Full-policy behavior cloning from explicit expert actions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import zlib

import torch
from torch.nn import functional as F

from .catalog import Catalog, RULES
from .features import batch
from .offline import eligible, expand_cards, split
from .policy import Policy


def expert_rows(rows):
    return [row for row in rows if row.get("teacher_agent") == "expert"
            and eligible("expert", row.get("teacher_method", ""))
            and len(row["legal_actions"]) > 1]


def load(folders):
    groups = {"train": [], "validation": []}
    games = Counter()
    seen = set()
    for folder in folders:
        info = json.loads((folder / "games.json").read_bytes())
        if info["rules"] != RULES:
            raise ValueError("wrong rules")
        for game in info["games"]:
            raw = zlib.decompress((folder / game["file"]).read_bytes())
            if raw in seen:
                continue
            seen.add(raw)
            rows = expert_rows(json.loads(raw))
            if rows:
                part = split(game["decks"])
                groups[part].extend(rows)
                games[part] += 1
    if not all(groups.values()):
        raise ValueError("need both training and validation examples")
    return groups, games


def prepare(rows, catalog):
    random.shuffle(rows)
    chunks = []
    for offset in range(0, len(rows), 64):
        group = rows[offset:offset+64]
        inputs = batch(group, catalog, indexed=True)
        labels = torch.tensor([row["chosen"] for row in group])
        if (labels < 0).any() or (labels >= inputs["act_keep"].sum(1)).any():
            raise ValueError("invalid action")
        chunks.append(({key: tensor.cuda() for key, tensor in inputs.items()}, labels.cuda()))
    return chunks


@torch.no_grad()
def evaluate(model, batches, cards):
    model.eval()
    total = correct = count = 0
    for inputs, labels in batches:
        logits = model(**expand_cards(inputs, cards))[0]
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
    return dict(nll=total/count, accuracy=correct/count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    args.out.mkdir(parents=True, exist_ok=False)
    model = Policy()
    model.restore(args.base)
    model.cuda().requires_grad_(True)
    rows, games = load(args.folders)
    info = dict(base=args.base.parent.name, games=games, device=torch.cuda.get_device_name(),
                rows={part: len(items) for part, items in rows.items()}, history=[])
    print(info, flush=True)
    catalog = Catalog()
    cards = catalog.features.cuda()
    train = prepare(rows["train"], catalog)
    validation = prepare(rows["validation"], catalog)
    info["missing"] = sorted(catalog.missing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)
    best = float("inf")
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            random.shuffle(train)
            for inputs, labels in train:
                optimizer.zero_grad(set_to_none=True)
                logits = model(**expand_cards(inputs, cards))[0]
                F.cross_entropy(logits, labels).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        metrics = evaluate(model, validation, cards)
        info["history"].append(metrics)
        print(epoch, metrics, flush=True)
        if metrics["nll"] < best:
            best = metrics["nll"]
            info["selected"] = epoch
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, args.out/"best.pt")
        (args.out/"metrics.json").write_text(json.dumps(info, indent=2), "utf8")
        if epoch - info["selected"] >= 3:
            break


if __name__ == "__main__":
    main()
