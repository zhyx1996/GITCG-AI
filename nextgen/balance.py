"""CUDA ablation on the same AWR deck split, with fixed input and early layers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .catalog import Catalog, TEXT, KINDS, ELEMENTS, TAGS
from .expert_bc import load
from .features import batch
from .offline import expand_cards, split
from .policy import Policy, losses
from .stages import action_family, chunks, save


WEIGHTS = {"switch": 2., "tune": 2., "play_card": 1.25}


def read_rows(archive, folders):
    groups, counts = load(folders)
    games = json.loads((archive/"manifest.json").read_bytes())["games"]
    parts = {g["game"]: split(g["decks"]) for g in games}
    remaining = {g["game"]: g["rows"] for g in games}
    if len(parts) != len(games):
        raise ValueError("duplicate game")
    with (archive/"candidates.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            meta = row.pop("provenance")
            game = meta["game"]
            remaining[game] -= 1
            if (meta["agent"] != "llm" or meta.get("mixed_game") or
                    len(row["legal_actions"]) < 2 or row.get("imitation_weight", 1) <= 0):
                continue
            groups[parts[game]].append(row)
    if any(remaining.values()):
        raise ValueError("archive count mismatch")
    return groups, counts


def configure(model, joint):
    model.requires_grad_(False)
    for module in (model.encoder.layers[-2:], model.encoder.norm, model.query,
                   model.query_norm, model.cross, model.compare, model.target_step,
                   model.policy, model.public_count):
        module.requires_grad_(True)
    model.value.requires_grad_(joint)


def subtype(row, catalog):
    if action_family(row) != "use_skill":
        return None
    key = row["legal_actions"][row["chosen"]].get("action_id")
    vector = catalog.lookup(key)
    offset = TEXT + 1 + len(KINDS) + len(ELEMENTS)
    return next((tag for tag in ("normal", "elemental", "burst")
                 if vector[offset + TAGS.index(tag)]), "other_skill")


def diagnostics(items):
    totals = defaultdict(list)
    for item in items:
        for key in ("all", item["verb"], item["skill"]):
            if key:
                totals[key].append(item)
    result = {}
    for key, rows in totals.items():
        n = len(rows)
        result[key] = dict(rows=n, predictions=Counter(r["pred"] for r in rows),
                           **{k: sum(r[k] for r in rows)/n for k in ("top1", "top3", "nll")})
    n = len(items)
    bins = defaultdict(list)
    for r in items:
        bins[min(9, int(r["p"]*10))].append(r["p"] - r["y"])
    result["value"] = dict(brier=sum((r["p"]-r["y"])**2 for r in items)/n,
                           ece=sum(abs(sum(v)) for v in bins.values())/n)
    return result


@torch.no_grad()
def validate(model, data, cards, catalog):
    model.eval()
    items = []
    for x, rows in data:
        logits, values, _ = model(**expand_cards(x, cards))
        top = logits.topk(min(3, logits.size(1))).indices.tolist()
        labels = torch.tensor([r["chosen"] for r in rows], device=logits.device)
        nll = F.cross_entropy(logits, labels, reduction="none").tolist()
        for r, ids, loss, p in zip(rows, top, nll, values.sigmoid().tolist()):
            items.append(dict(verb=action_family(r), skill=subtype(r, catalog),
                              pred=r["legal_actions"][ids[0]]["verb"], nll=loss,
                              top1=r["chosen"] == ids[0], top3=r["chosen"] in ids,
                              p=p, y=r["outcome"]))
    return diagnostics(items)


def run(args, data, cards, catalog, name, weights, value_weight):
    folder = args.out/name
    folder.mkdir()
    model = Policy()
    model.restore(args.base)
    if model.critic is not None:
        raise ValueError("joint comparison requires shared encoder")
    configure(model, value_weight > 0)
    model.cuda()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    rng = random.Random(42)
    torch.manual_seed(42)
    train = data["train"].copy()
    history = []
    best = float("inf")
    for epoch in range(5):
        if epoch:
            rng.shuffle(train)
            model.train()
            model.encoder.layers[:4].eval()
            for x, rows in train:
                out = model(**expand_cards(x, cards))
                result = losses(out, rows)
                objective = result["imitation"] + .05*result["auxiliary"]
                if weights:
                    labels = torch.tensor([r["chosen"] for r in rows], device="cuda")
                    w = out[0].new_tensor([weights.get(action_family(r), 1.) *
                                           r.get("imitation_weight", 1.) for r in rows])
                    objective = (F.cross_entropy(out[0], labels, reduction="none") * w).sum()/w.sum()
                    objective = objective + .05*result["auxiliary"]
                if value_weight:
                    objective = objective + value_weight*result["value"]
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
        report = validate(model, data["validation"], cards, catalog)
        history.append(report)
        score = report["all"]["nll"]
        if score < best:
            best, selected = score, epoch
            save(model, folder)
        print(name, epoch, round(score, 4), report["all"]["top1"], flush=True)
        info = dict(base=args.base.parent.name, weights=weights, value_weight=value_weight,
                    history=history, selected=selected)
        (folder/"metrics.json").write_text(json.dumps(info, indent=2), "utf8")
        if epoch - selected >= 2:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    random.seed(42)
    groups, counts = read_rows(args.archive, args.folders)
    catalog = Catalog()
    cards = catalog.features.cuda()
    data = {}
    info = dict(device=torch.cuda.get_device_name(), expert_games=counts)
    for part, rows in groups.items():
        random.shuffle(rows)
        info[part] = Counter(map(action_family, rows))
        data[part] = [({k: v.cuda() for k, v in batch(chunk, catalog, indexed=True).items()}, chunk)
                      for chunk in chunks(rows)]
    info["missing"] = sorted(catalog.missing)
    print(info, flush=True)
    (args.out/"data.json").write_text(json.dumps(info, indent=2), "utf8")
    for spec in [("control", {}, 0), ("balanced", WEIGHTS, 0), ("joint", WEIGHTS, .1)]:
        run(args, data, cards, catalog, *spec)


if __name__ == "__main__":
    main()
