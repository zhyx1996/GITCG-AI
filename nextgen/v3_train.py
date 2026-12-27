"""Offline V3 warmup. Input is the single-seat v2_ppo_collect archive format."""
import argparse
import json
from pathlib import Path
import random
import zlib

import torch

from .catalog import Catalog
from .ledger_policy import LedgerPolicy
from .v3 import V3Policy, supervised_step


def load_game(path):
    game = json.loads(zlib.decompress(path.read_bytes()))
    rows = game["actions"]
    seat = game["seat"]
    if seat not in (0, 1) or game["agents"][seat] != "transformer":
        raise ValueError(f"invalid learner in {path}")
    last = -1
    for row in rows:
        turn = row["global"]["round"]
        if (turn < last or not 0 <= row["chosen"] < len(row["legal_actions"])
                or "old_logp" not in row or "provenance" in row):
            raise ValueError(f"invalid action in {path}")
        last = turn
    return game["seed"], rows


def split(folder, limit, seed):
    files = sorted(folder.rglob("*.json.z"))
    random.Random(seed).shuffle(files)
    groups = {}
    for path in files:
        key, rows = load_game(path)
        if len(rows) > 1:
            groups.setdefault(key, []).append(path)
        if limit and len(groups) >= limit:
            break
    if len(groups) < 2:
        raise ValueError("need at least two distinct game seeds")
    n = max(1, len(groups)//10)
    keys = list(groups)
    return [[p for k in part for p in groups[k]] for part in (keys[n:], keys[:n])]


def batches(paths, size, rng):
    paths = list(paths)
    rng.shuffle(paths)
    pending = []
    for path in paths:
        _, rows = load_game(path)
        pending.extend(zip(rows, rows[1:]))
        if len(pending) >= size * 4:
            rng.shuffle(pending)
            while len(pending) >= size:
                yield pending[-size:]
                del pending[-size:]
    while pending:
        yield pending[:size]
        del pending[:size]


def run(model, teacher, catalog, paths, args, epoch, opt=None):
    model.train(opt is not None)
    latent = preview = copy = labels = count = 0
    totals, counts = {}, {}
    for pairs in batches(paths, args.batch, random.Random(args.seed + epoch)):
        with torch.set_grad_enabled(opt is not None):
            _, loss, aux, n, baseline, heads = supervised_step(model, teacher, pairs, catalog, horizons=True)
            total = loss + args.preview * aux
            for key, value in heads.items():
                total = total + (.1 if key in ("reply","combat","reach","first","outcome") else 1.)*value
                size = sum(key in (r if key=="outcome" else r.get("horizons_v2",r.get("horizons_v1",{}))) for r,_ in pairs)
                totals[key] = totals.get(key,0.)+value.item()*size
                counts[key] = counts.get(key,0)+size
            if not torch.isfinite(total):
                raise FloatingPointError("non-finite V3 loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        count += len(pairs)
        labels += n
        latent += loss.item()*len(pairs)
        copy += baseline.item()*len(pairs)
        preview += aux.item()*n
    return dict(transitions=count, cosine_error=latent/count, copy_error=copy/count,
                horizon_counts=counts, horizons={k:v/counts[k] for k,v in totals.items()},
                preview_labels=labels, preview_loss=preview/labels if labels else None)


def main():
    p = argparse.ArgumentParser()
    for name in ("source", "games", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--limit", type=int, default=0, help="number of distinct seeds; 0 uses all")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--preview", type=float, default=.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rules", choices=["v7.2.0", "v7.3.0"], default="v7.3.0")
    args = p.parse_args()
    if min(args.batch, args.epochs) < 1 or args.limit < 0 or args.preview < 0:
        p.error("invalid training settings")
    torch.manual_seed(args.seed)
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    teacher = LedgerPolicy()
    teacher.load_state_dict(state)
    teacher.to(args.device).eval().requires_grad_(False)
    model = V3Policy.from_v2(state).to(args.device).requires_grad_(False)
    model.dynamics.requires_grad_(True)
    model.dynamics.score.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    catalog = Catalog(rules=args.rules)
    train, valid = split(args.games, args.limit, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(config=vars(args), train=train, valid=valid)
    (args.out/"split.json").write_text(json.dumps(info, default=str), encoding="utf8")
    best = float("inf")
    for epoch in range(args.epochs+1):
        stats = dict(epoch=epoch)
        if epoch:
            stats["train"] = run(model, teacher, catalog, train, args, epoch, opt)
        stats["valid"] = run(model, teacher, catalog, valid, args, 0)
        print(stats, flush=True)
        with (args.out/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(stats), file=f)
        if epoch:
            tmp = args.out/"pending.pt"
            torch.save(model.state_dict(), tmp)
            tmp.replace(args.out/"last.pt")
            if stats["valid"]["cosine_error"] < best:
                best = stats["valid"]["cosine_error"]
                torch.save(model.state_dict(), tmp)
                tmp.replace(args.out/"best.pt")


if __name__ == "__main__":
    main()
