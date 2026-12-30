"""Read-only V3.3 rollout audit, including saved action/payment alignment."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import zlib

from bridge import ELEMENTS, require
from .payments import generic_options


def validate_choice(row, *, deep=False):
    actions, selected = row["legal_actions"], row["chosen"]
    require(type(selected) is int and 0 <= selected < len(actions), "invalid choice")
    logp = row["old_logp"]
    require(type(logp) in (float, int) and math.isfinite(logp) and logp <= 1e-6,
            "invalid behavior probability")
    if row["phase"] == "action":
        plans, joint = row["pay31"], row["joint_chosen"]
        require(row["payment_version"] == 32 and type(joint) is int and 0 <= joint < len(plans)
                and type(plans[joint][0]) is int and plans[joint][0] == selected,
                "different base action and paid action")
        if deep:
            expected = generic_options(row)
            require(len(plans) == len(expected) and all(tuple(a) == b for a, b in zip(plans, expected)),
                    "payment enumeration differs from visible costs")
    else:
        require(row["phase"] in ("roll", "mulligan", "choice", "choose_active", "forced_switch")
                and not any(k in row for k in ("pay31", "joint_chosen", "payment_version")),
                "unexpected preparation payment")
    if not deep:
        return
    hands = {e["ref"] for e in row["entities"] if e["kind"] == "hand_card"}
    require(len(hands) == len(row["own_modifiers"]) and
            hands == {ref for ref, _ in row["state_costs"] if isinstance(ref, str)}, "missing hand data")
    if row["phase"] == "roll":
        from arena.preparation import options
        team = next(e["features"] for e in row["entities"] if e["ref"] == "self")
        dice = [i for i, face in enumerate(ELEMENTS, 1) for _ in range(team["dice_" + face])]
        require(len(dice) == team["dice_count"] and
                [a for a, _ in options("roll", {"dice": dice})] == actions, "reroll candidates differ")


def audit(root, through=None, start=1):
    from .v2_online import validate_rollout
    from .mcp_archive import visible_observation
    metrics = json.loads((root/"metrics.json").read_bytes())
    env = json.loads((root/"environment.json").read_bytes())
    through = len(metrics) if through is None else through
    require(1 <= start <= through <= len(metrics), "only completed batches can be audited")
    count, rolls, seeds = Counter(), defaultdict(Counter), set()
    for n in range(start, through+1):
        folder = root/f"batch-{n:02}"
        manifest = json.loads((folder/"manifest.json").read_bytes())
        expected = env["start"] if n == 1 else sha256((root/f"policy-{n-1:02}.pt").read_bytes()).hexdigest()
        require(len(manifest["jobs"]) == 256 and manifest["behavior"] == expected,
                "wrong behavior checkpoint or batch size")
        decisions = 0
        for i, job in enumerate(manifest["jobs"]):
            path = folder/f"{i:03}.json.z"
            try:
                game = json.loads(zlib.decompress(path.read_bytes()))
                validate_rollout(job, game)
                key = (game["seed"], game["seat"])
                require(key not in seeds, "duplicate rollout seed and seat")
                seeds.add(key)
                deck = game["decks"][game["seat"]]
                count["games"] += 1
                for row in game["actions"]:
                    visible_observation(row)
                    validate_choice(row, deep=True)
                    decisions += 1
                    count[row["phase"]] += 1
                    count["payments"] += len(row.get("pay31", ()))
                    if row["phase"] == "roll":
                        team = next(e["features"] for e in row["entities"] if e["ref"] == "self")
                        chosen = row["legal_actions"][row["chosen"]]["features"]
                        for name in (deck, "all"):
                            rolls[name]["rolls"] += 1
                            for face in ELEMENTS:
                                rolls[name][face] += team["dice_"+face]
                                rolls[name]["reroll_"+face] += chosen["payment_"+face]
            except Exception as exc:
                raise ValueError(f"{path}: {exc}") from exc
        require(decisions == metrics[n-1]["decisions"], "decision count mismatch")
        print("verified", n, decisions, flush=True)
    return dict(start=start, through=through, counts=count, rolls=rolls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument("--start", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.through, args.start)))
