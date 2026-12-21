"""Build a local candidate pool from completed collections and arena matches."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from baseline.baseline import RULES
from bridge import require
from .verify import verified_rows
from .view import compact


def candidate(row, agent, winner):
    meta = row["provenance"]
    seat, index = meta["seat"], row["chosen"]
    moves = row["legal_actions"]
    require(seat in (0, 1) and winner in (0, 1, None), "seat or outcome")
    require(type(index) is int and 0 <= index < len(moves) == meta["legal"]
            and index == meta["chosen"] and moves[index]["verb"] == meta["verb"], "choice")
    for entity in row["entities"]:
        if entity["side"] == "opponent":
            require(entity["kind"] != "hand_card" and not any(
                key.startswith("dice_") and key != "dice_count" for key in entity["features"]),
                "hidden opponent info")
    if len(moves) == 1 or agent != "llm":
        return None
    require(meta.get("method", meta["source"]) == "teacher" and meta.get("request"), "teacher origin")
    record = {k: row[k] for k in ("phase", "global", "entities", "legal_actions", "history",
                                   "resources", "chosen", "next_public_count") if k in row}
    record["public_history"] = meta["public_history"]
    record["outcome"] = .5 if winner is None else float(winner == seat)
    record["imitation_weight"] = 1.0
    origin = dict(agent=agent, seat=seat, step=meta["step"])
    origin.update({k: meta[k] for k in ("model", "prompt_version", "requested_effort",
                                       "response_model", "audit_hash_verified") if k in meta})
    record["provenance"] = origin
    return record


def games(path):
    report = json.loads(path.read_bytes())
    folder = path.parent
    if report.get("rules") != RULES:
        return
    if report.get("mode") == "api":
        grouped = defaultdict(list)
        for row in verified_rows(folder, strict_prompt=False):
            grouped[row["provenance"]["game"]].append(row)
        for game in report["games"]:
            if game["status"] == "FINISHED" and game["rows"]:
                yield game["game"], game["deck_ids"], [
                    candidate(row, "llm", game["winner"]) for row in grouped[game["game"]]]
    elif "llm" in report.get("agents", []) and (folder/"decisions.jsonl").exists():
        rows = []
        with (folder/"decisions.jsonl").open(encoding="utf8") as stream:
            for step, line in enumerate(stream):
                row = json.loads(line)
                meta = row["provenance"]
                agent = report["agents"][meta["seat"]]
                require(meta["step"] == step and meta["agent"] == agent, "arena origin")
                rows.append(candidate(row, agent, report["winner"]))
        require(len(rows) == report["steps"], "incomplete arena game")
        yield folder.name, report["decks"], rows


def build(roots, out, *, verified_steps=None):
    out.mkdir(parents=True, exist_ok=False)
    counts, seen, manifest = Counter(), set(), []
    with (out/"candidates.jsonl").open("x", encoding="utf8") as stream:
        for root in roots:
            require(root.is_dir(), "missing input directory")
            for path in sorted(root.rglob("report.json")):
                for source, decks, records in games(path):
                    rows = [row for row in records if row]
                    if verified_steps is not None:
                        by_step = verified_steps.get(source, {})
                        rows = [r for r in rows if r["provenance"]["step"] in by_step]
                        for row in rows:
                            origin = row["provenance"]
                            origin["served"] = by_step[origin["step"]]
                            origin["mixed_game"] = True
                    digest = sha256(compact(rows).encode()).hexdigest()
                    if not rows or digest in seen:
                        continue
                    seen.add(digest)
                    manifest.append(dict(game=digest, source=source, decks=decks, rows=len(rows)))
                    for row in rows:
                        row["provenance"]["game"] = digest
                        counts[row["provenance"]["agent"]] += 1
                        stream.write(compact(row)+"\n")
    (out/"manifest.json").write_text(compact(dict(counts=counts, games=manifest)), "utf8")
    print(len(manifest), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.roots, args.out)
