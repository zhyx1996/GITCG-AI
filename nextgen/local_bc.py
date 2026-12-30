"""Build versioned, seat-only offline data. No PPO ratios or future labels."""
import argparse
import json
import os
import zlib
from collections import Counter
from hashlib import sha256
from pathlib import Path
if __name__ == "__main__":
    os.environ.setdefault("GITCG_RULES", "v7.3.0")

from bridge import require
from .mcp_archive import ROW_FIELDS, visible_observation

SOURCE = Path("runs/v33-local-bc")


def select_snapshot(root, parent, source=SOURCE):
    """A resumed run must keep its original examples even after new imports."""
    name = "mcp-bc.json.z"
    stamp = root / "environment.json"
    if stamp.is_file():
        expected = json.loads(stamp.read_bytes())["mcp_source"]
        for path in (root/name, source/name, parent/name):
            if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
                return path
        raise ValueError("original imitation snapshot unavailable")
    if not source.exists():
        return parent/name
    path = source/name
    require(path.is_file() and (source/"manifest.json").is_file(), "incomplete local imitation import")
    require(sha256(path.read_bytes()).hexdigest() == json.loads(
        (source/"manifest.json").read_bytes())["sha256"], "local imitation snapshot changed")
    return path


def demonstration(row):
    require(type(row["chosen"]) is int and 0 <= row["chosen"] < len(row["legal_actions"]),
            "invalid choice")
    result = {k:row[k] for k in ROW_FIELDS if k in row and k not in ("preview_v1","next_public_count")}
    visible_observation(result)
    return result


def human_preparation(rows):
    phases = {"mulligan": "mulligan", "roll": "reroll", "choice": "choose_option",
              "choose_active": "choose_active", "forced_switch": "choose_active"}
    selected = []
    for row in rows:
        meta = row["provenance"]
        if meta["seat"] == 1:
            continue
        require(meta["seat"] == 0 and row["phase"] in phases and
                all(a["verb"] == phases[row["phase"]] for a in row["legal_actions"]),
                "unexpected human preparation")
        item = demonstration(row)
        forced = len(row["legal_actions"]) == 1
        require(meta["method"] == ("forced" if forced else "human"), "invalid preparation source")
        if not forced:
            selected.append(item)
    return selected


def build(out=SOURCE, *, recover_human=False):
    seen, groups, rows, games = set(), [], [], []
    counts = Counter()
    out.mkdir(parents=True, exist_ok=False)
    for origin, method, filename in (("human","human","decisions.jsonl"), ("mcp","agent","agent.jsonl")):
        for report in sorted(Path("runs",origin).glob("*/report.json")):
            d = json.loads(report.read_bytes())
            if d["rules"] != "v7.3.0":
                counts["other_version"] += 1
                continue
            require(d["agents"] == [method, "transformer"] and d.get("human_seat",0)==0, "unexpected seats")
            require(d["winner"] in (0,1), "incomplete game")
            selected = []
            methods = Counter()
            events = [json.loads(line) for line in report.with_name(filename).read_bytes().splitlines()]
            preparation = []
            verified = False
            if origin == "human":
                if recover_human and d.get("initial_order"):
                    from arena.human_replay import recover
                    preparation, actions = recover(report.parent, include_actions=True)
                    for event, replay in zip(events, actions, strict=True):
                        for key in ROW_FIELDS:
                            if key in replay and key not in ("chosen", "next_public_count", "preview_v1"):
                                event[key] = replay[key]
                    verified = True
                    counts["replayed_games"] += 1
                elif report.with_name("preparation.jsonl").is_file():
                    preparation = [json.loads(line) for line in
                                   report.with_name("preparation.jsonl").read_bytes().splitlines()]
            for r in events:
                meta = r["provenance"]
                if meta["seat"] != 0:
                    require(origin=="human" and meta["seat"]==1, "invalid seat")
                    continue
                methods[meta["method"]] += 1
                require(meta["method"] in (method,"forced") and r["phase"]=="action", "unexpected action")
                require(type(r["chosen"]) is int and 0 <= r["chosen"] < len(r["legal_actions"]), "invalid choice")
                if len(r["legal_actions"]) <= 1 or meta["method"]=="forced":
                    continue
                selected.append(demonstration(r))
            require(methods == Counter(d["methods"][0]), "decision count mismatch")
            key = sha256(json.dumps([d["seed"],d["decks"],[r["chosen"] for r in selected]]).encode()).hexdigest()
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            extra = human_preparation(preparation)
            selected.extend(extra)
            if extra:
                counts["human_preparation"] += len(extra)
                counts.update("human_" + r["phase"] for r in extra)
            game = origin + "-" + report.parent.name
            win = d["winner"]==0
            entry = dict(game=game, decks=d["decks"], seed=d["seed"], win=win, decisions=len(selected),
                         checkpoint=d.get("checkpoint_sha256"), replay_verified=verified, preparation=len(extra))
            games.append(entry)
            counts[origin+"_games"] += 1
            counts[origin+"_decisions"] += len(selected)
            (out/(game+".z")).write_bytes(zlib.compress(json.dumps(selected).encode(),1))
            if win and selected:
                counts[origin+"_wins"] += 1
                counts[origin+"_bc"] += len(selected)
                groups.append([game,d["seed"],len(selected)])
                rows.extend(dict(r,bc_origin=origin) for r in selected)
    require(counts["human_bc"] and counts["mcp_bc"], "missing source")
    payload = zlib.compress(json.dumps(dict(games=groups,rows=rows)).encode())
    (out/"manifest.json").write_text(json.dumps(dict(counts=counts,games=games,
        sha256=sha256(payload).hexdigest()),ensure_ascii=False,indent=2),"utf8")
    (out/"mcp-bc.json.z").write_bytes(payload)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=SOURCE)
    parser.add_argument("--recover-human", action="store_true",
                        help="replay complete recorded games and verify every decision")
    args = parser.parse_args()
    build(args.out, recover_human=args.recover_human)
