"""Freeze completed winning MCP actions for auxiliary imitation only."""
import json
import zlib
from hashlib import sha256
from pathlib import Path
from .mcp_archive import visible_observation


def freeze(root, source):
    env = json.loads((root/"environment.json").read_bytes())
    seen, games, rows = set(), [], []
    for path in sorted(source.glob("*/report.json")):
        report = json.loads(path.read_bytes())
        if (report.get("checkpoint_sha256") != env["start"]
                or report["rules"] != env["rules"]
                or report["agents"] != ["agent", "transformer"]
                or report["winner"] != 0 or report["seed"] in seen):
            continue
        decisions = []
        for line in path.with_name("agent.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            meta = row.pop("provenance")
            row.pop("next_public_count", None)
            if len(row["legal_actions"]) <= 1:
                continue
            if (meta["seat"] != 0 or meta["method"] != "agent" or row["phase"] != "action"
                    or not 0 <= row["chosen"] < len(row["legal_actions"])):
                raise ValueError(path)
            visible_observation(row)
            decisions.append(row)
        if decisions:
            seen.add(report["seed"])
            games.append([path.parent.name, report["seed"], len(decisions)])
            rows.extend(decisions)
    if not rows:
        raise ValueError("No complete MCP wins")
    with (root/"mcp-bc.json.z").open("xb") as f:
        f.write(zlib.compress(json.dumps(dict(games=games, rows=rows)).encode()))
    print(len(games), len(rows))


def load(root, metrics):
    path = root/"mcp-bc.json.z"
    expected = metrics[-1].get("mcp_bc_sha") if metrics else None
    if not expected and not path.exists():
        return [], None
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected and expected != digest:
        raise ValueError("MCP imitation snapshot changed")
    data = json.loads(zlib.decompress(raw))
    if not data["rows"] or sum(g[2] for g in data["games"]) != len(data["rows"]):
        raise ValueError("incomplete MCP imitation snapshot")
    for row in data["rows"]:
        visible_observation(row)
        if ("pay31" in row or len(row["legal_actions"]) < 2 or type(row["chosen"]) is not int
                or not 0 <= row["chosen"] < len(row["legal_actions"])):
            raise ValueError("invalid MCP imitation action")
    print("MCP imitation games", len(data["games"]), "actions", len(data["rows"]), digest, flush=True)
    return data["rows"], digest
