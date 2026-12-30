"""CPU-only action-level diagnostics. Imitation agreement is not win rate."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zlib

import torch

from agents.inference import _load_policy
from bridge import ELEMENTS, require
from .mcp_archive import visible_observation
from .ppo_bc import with_payments


def demonstrations(root):
    raw = (root / "mcp-bc.json.z").read_bytes()
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(sha256(raw).hexdigest() == manifest["sha256"], "wrong BC snapshot")
    games = {game["game"]: game for game in manifest["games"]}
    data = json.loads(zlib.decompress(raw))
    offset = 0
    for name, seed, count in data["games"]:
        game = games[name]
        require(game["seed"] == seed and game["win"] and game["decisions"] == count,
                "BC game metadata mismatch")
        for row in data["rows"][offset:offset+count]:
            if row["bc_origin"] == "human":
                visible_observation(row)
                require(name.startswith("human-"), "BC origin mismatch")
                yield game["decks"][0], row
        offset += count
    require(offset == len(data["rows"]), "BC length mismatch")


def action_probs(scores, features):
    """The deployment policy before top-p, marginalizing legal dice payments."""
    p = scores.float().softmax(-1)
    if "pay_data" in features:
        p = p.new_zeros(features["act_keep"].shape).scatter_add_(
            1, features["pay_data"][..., 0].long(), p)
    require(torch.isfinite(p).all() and not p[~features["act_keep"]].any(), "invalid probabilities")
    return p


def roll_difference(row, pick):
    """Compare unordered dice counts. Repeated faces are interchangeable."""
    stock = next(e["features"] for e in row["entities"] if e["ref"] == "self")
    moves = row["legal_actions"]
    target = moves[row["chosen"]]["features"]
    predicted = moves[pick]["features"]
    result = Counter()
    for face in ELEMENTS:
        n = stock["dice_" + face]
        a, b = target["payment_" + face], predicted["payment_" + face]
        require(0 <= a <= n and 0 <= b <= n, "reroll outside available dice")
        result["dice"] += n
        result["human_rerolled"] += a
        result["model_rerolled"] += b
        result["different_dice"] += abs(a-b)
        result["extra_" + face] += max(0,b-a)
        result["missing_" + face] += max(0,a-b)
    result["distance_" + str(result["different_dice"])] += 1
    return result


@torch.inference_mode()
def measure(path, samples, batch_size=12):
    model, catalog = _load_policy(path, torch.device("cpu"), 42)
    require(hasattr(model, "dice_projection"), "expected V3.2 or V3.3")
    report = {}
    for start in range(0, len(samples), batch_size):
        decks, group = zip(*samples[start:start+batch_size])
        joint = [with_payments(r) for r in group]
        x = model.batch_inputs(joint, catalog)
        plain = model.batch_inputs(group, catalog)
        ref = action_probs(model(**x)[0], x)
        other = {"bc": action_probs(model(**plain)[0], plain),
                 "no_dynamics": action_probs(model(**x, use_dynamics=False)[0], x)}
        if hasattr(model, "hand_projection"):
            # Remove only the new input projections, retain the same catalog.
            stripped = {k:v for k,v in x.items() if k not in (
                "hand_state", "entity_flags", "entity_counters", "card_extra",
                "skill_card", "skill_info", "skill_owner")}
            other["no_details"] = action_probs(model(**stripped)[0], stripped)
        for i, r in enumerate(group):
            target = r["chosen"]
            pick = ref[i].argmax().item()
            stats = dict(n=1, agree=int(pick == target), nll=-ref[i,target].double().log().item())
            if r["phase"] == "roll":
                stats.update(roll_difference(r, pick))
            for key, p in other.items():
                pred = p[i].argmax().item()
                stats[key+"_flip"] = int(pick != pred)
                stats[key+"_agree"] = int(pred == target)
                stats[key+"_tv"] = (p[i]-ref[i]).abs().sum().item()*.5
            for key in ("all", decks[i], "phase/" + r["phase"]):
                report.setdefault(key, Counter()).update(stats)
    for item in report.values():
        for key in list(item):
            if key.endswith("_tv") or key == "nll":
                item[key] /= item["n"]
    return dict(checkpoint=str(path), sha=sha256(path.read_bytes()).hexdigest(), report=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/v33-local-bc"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    examples = list(demonstrations(args.source))
    require(examples, "no local human demonstrations")
    for file in args.checkpoints:
        print(json.dumps(measure(file, examples), allow_nan=False), flush=True)
