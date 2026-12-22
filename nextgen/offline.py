"""Offline Monte Carlo AWR on frozen gpu500 representations."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zlib

import torch
from torch.nn import functional as F

from .bench_value import load
from .catalog import Catalog, RULES
from .features import batch
from .policy import Policy


def split(pair):
    digest = hashlib.sha256(json.dumps(sorted(pair)).encode()).digest()
    return "validation" if digest[0] < 40 else "train"


def eligible(agent, method):
    return (agent == "expert" and method.startswith("deck/")) or (
        agent == "llm" and method == "teacher")


def mcp_examples(archive):
    manifest = json.loads((archive/"manifest.json").read_bytes())
    if (manifest.get("schema") != "piovium-training-archive-v1" or
            manifest.get("source") != "mcp" or
            manifest.get("role") != "value/opponent-pool"):
        raise ValueError("not an MCP value archive")
    expected = {game["game"]: game for game in manifest["games"]}
    grouped = defaultdict(list)
    for line in (archive/"candidates.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        meta = row.pop("provenance")
        if meta.get("agent") != "mcp-agent" or meta.get("source") != "mcp":
            raise ValueError("invalid MCP provenance")
        if row.get("imitation_weight") != 0:
            raise ValueError("MCP imitation weight must be zero")
        grouped[meta["game"]].append((row, None))
    if set(grouped) != set(expected):
        raise ValueError("MCP archive game mismatch")
    for name, game in expected.items():
        records = grouped[name]
        if len(records) != game["rows"]:
            raise ValueError("MCP archive row count mismatch")
        yield split(game["decks"]), "mcp", records


def examples(root, archive, hf, count, stats, extra=(), mcp_archives=()):
    manifest = json.loads((archive/"manifest.json").read_bytes())["games"]
    sources = {game["source"] for game in manifest}
    grouped = defaultdict(list)
    for line in (archive/"candidates.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        meta = row.pop("provenance")
        assert meta["agent"] == "llm"
        grouped[meta["game"]].append((row, "llm"))
    for game in manifest:
        records = grouped.pop(game["game"])
        assert len(records) == game["rows"]
        yield split(game["decks"]), "magpie", records
    assert not grouped
    for path in sorted(root.rglob("decisions.jsonl")):
        report = path.parent/"report.json"
        if not report.exists() or path.parent.name in sources:
            continue
        info = json.loads(report.read_bytes())
        if info["rules"] != RULES or "llm" not in info["agents"]:
            continue
        records = []
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            meta = row.pop("provenance")
            seat = meta["seat"]
            assert meta["agent"] == info["agents"][seat] and meta["step"] == len(records)
            row["outcome"] = .5 if info["winner"] is None else float(info["winner"] == seat)
            agent = meta["agent"] if eligible(meta["agent"], meta["method"]) else None
            records.append((row, agent))
        assert len(records) == info["steps"]
        yield split(info["decks"]), "arena", records
    seen = set()
    for name in ("teacher-local-50", "local-mix-100-r2", "local-mix-smoke", *extra):
        folder = root/name
        info = json.loads((folder/"games.json").read_bytes())
        assert info["rules"] == RULES
        for game in info["games"]:
            rows = json.loads(zlib.decompress((folder/game["file"]).read_bytes()))
            assert len(rows) == game["rows"]
            records = []
            for row in rows:
                agent = row.pop("teacher_agent", None)
                method = row.pop("teacher_method", "")
                records.append((row, agent if eligible(agent, method) else None))
            digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).digest()
            if digest in seen:
                stats["duplicate_local"] += 1
                continue
            seen.add(digest)
            yield split(game["decks"]), "local", records
    for folder in mcp_archives:
        yield from mcp_examples(folder)
    for index, game in enumerate(load(hf, count)):
        yield "validation" if index % 8 == 0 else "train", "hf", [(row, None) for row in game]


def advantage_weights(returns, baseline):
    return ((returns - baseline) / .4).exp().clamp(max=8)


def expand_cards(inputs, cards):
    expanded = dict(inputs)
    for key in ("entity_card", "move_card", "hist_cards", "opp_card"):
        expanded[key] = cards[inputs[key].squeeze(-1).long()]
    return expanded


def encode(model, games, stats, paired=False):
    catalog = Catalog()
    cards = catalog.features.cuda()
    cache = {}

    def capture(name):
        def hook(module, inputs):
            cache[name] = inputs[0].detach()
        return hook

    hooks = [model.value.register_forward_pre_hook(capture("state")),
             model.policy.register_forward_pre_hook(capture("moves"))]
    grouped = defaultdict(list)
    for part, source, records in games:
        stats[f"{part}/{source}/games"] += 1
        for row, agent in records:
            assert row["outcome"] in (0, .5, 1)
            if agent and len(row["legal_actions"]) > 1:
                assert 0 <= row["chosen"] < len(row["legal_actions"])
                stats[f"{part}/policy/{agent}"] += 1
            else:
                row["legal_actions"] = []
            grouped[part, source, bool(row["legal_actions"])].append(row)
    encoded = defaultdict(list)
    for (part, source, actor), rows in grouped.items():
        print(part, source, actor, len(rows), flush=True)
        stats[f"{part}/{source}/states"] += len(rows)
        for start in range(0, len(rows), 64):
            group = rows[start:start+64]
            features = batch(group, catalog, state_only=not actor, indexed=True)
            inputs = {key: tensor.cuda() for key, tensor in features.items()}
            logits = model(**expand_cards(inputs, cards))[0]
            states = cache["state"]
            returns = states.new_tensor([row["outcome"] for row in group])
            entry = (states, returns, source)
            if actor:
                chosen = torch.tensor([row["chosen"] for row in group], device="cuda")
                entry += (cache["moves"], chosen, logits.softmax(-1), logits.isfinite(),
                          inputs if paired else None)
            encoded[part].append(entry)
    for hook in hooks:
        hook.remove()
    print("missing", sorted(catalog.missing), flush=True)
    return encoded, sorted(catalog.missing), cards


def step(loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [param for group in optimizer.param_groups for param in group["params"]]
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()


def fit_value(model, data):
    model.value.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.value.parameters(), lr=.0003)
    states, targets = [torch.cat([entry[index] for entry in data["train"]]) for index in (0, 1)]
    history = []
    best = float("inf")
    for epoch in range(9):
        if epoch:
            for ids in torch.randperm(len(states), device="cuda").split(256):
                logits = model.value(states[ids]).flatten()
                step(F.binary_cross_entropy_with_logits(logits, targets[ids]), optimizer)
        with torch.no_grad():
            errors = defaultdict(list)
            for inputs, returns, source, *_ in data["validation"]:
                errors[source].append((model.value(inputs).flatten().sigmoid()-returns).square())
            metrics = {source: torch.cat(values).mean().item() for source, values in errors.items()}
            score = torch.cat(sum(errors.values(), [])).mean().item()
            history.append(dict(overall=score, **metrics))
            if score < best:
                best, selected = score, deepcopy(model.value.state_dict())
    model.value.load_state_dict(selected)
    model.value.requires_grad_(False)
    return history


def actor_parameters(model, unfreeze):
    model.policy.requires_grad_(True)
    params = [dict(params=model.policy.parameters(), lr=5e-5)]
    if unfreeze:
        if model.critic is None:
            model.split_value()
        layers = model.encoder.layers[-2:]
        layers.requires_grad_(True)
        params.append(dict(params=layers.parameters(), lr=8e-6))
    return params


def fit_actor(model, data, cards=None):
    optimizer = torch.optim.AdamW(actor_parameters(model, cards is not None))
    groups = {}
    for part, entries in data.items():
        groups[part] = []
        for states, returns, source, *actions in entries:
            if actions:
                weights = advantage_weights(returns, model.value(states).flatten().sigmoid())
                groups[part].append((weights, *actions))

    def objective(group):
        weights, moves, chosen, reference, mask, inputs = group
        if cards is None:
            logits = model.policy(moves).squeeze(-1).masked_fill(~mask, -torch.inf)
        else:
            logits = model(**expand_cards(inputs, cards))[0]
        nll = F.cross_entropy(logits, chosen, reduction="none")
        logp = logits.log_softmax(-1).masked_fill(~mask, 0.)
        kl = (reference * (reference.clamp_min(1e-30).log() - logp)).sum(-1)
        return weights * nll, kl, weights

    history = []
    best = float("inf")
    for epoch in range(6):
        if epoch:
            for index in torch.randperm(len(groups["train"])).tolist():
                weighted, kl, weights = objective(groups["train"][index])
                step(weighted.sum()/weights.sum() + .5*kl.mean(), optimizer)
        with torch.no_grad():
            weighted, kl, weights = [torch.cat(items) for items in zip(*map(objective, groups["validation"]))]
            score = (weighted.sum()/weights.sum() + .5*kl.mean()).item()
            history.append(dict(objective=score, kl=kl.mean().item()))
            print(epoch, history[-1], flush=True)
            if score < best:
                best, selected = score, deepcopy(model.state_dict())
    model.load_state_dict(selected)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("hf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--extra-local", nargs="+", default=[])
    parser.add_argument("--mcp-archive", action="append", type=Path, default=[],
                        help="validated MCP value/opponent-pool archive")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Policy()
    model.restore(args.checkpoint)
    model.cuda().eval().requires_grad_(False)
    stats = Counter()
    games = examples(args.root, args.archive, args.hf, args.games, stats, args.extra_local,
                     args.mcp_archive)
    data, missing, cards = encode(model, games, stats, args.paired)
    print(stats, flush=True)
    value = fit_value(model, data)
    rng = torch.get_rng_state()
    for depth in ([0, 2] if args.paired else [0]):
        torch.set_rng_state(rng)
        candidate = deepcopy(model)
        actor = fit_actor(candidate, data, cards if depth else None)
        folder = args.out
        if args.paired:
            folder = folder / ("last2" if depth else "heads")
            folder.mkdir()
        metrics = dict(stats=stats, missing=missing, validation_brier=value, validation_actor=actor,
                       extra_local=args.extra_local, unfreeze=depth,
                       base_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                       device=torch.cuda.get_device_name())
        (folder/"metrics.json").write_text(json.dumps(metrics, indent=2), "utf8")
        torch.save({key: tensor.cpu() for key, tensor in candidate.state_dict().items()}, folder/"best.pt")


if __name__ == "__main__":
    main()
