"""Validate completed MCP games and package them as value/opponent-pool material."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bridge import require
from .catalog import RULES


SCHEMA = "piovium-training-archive-v1"
MCP_SCHEMA = "piovium-mcp-training-v1"
ROW_FIELDS = ("phase", "global", "entities", "legal_actions", "history",
              "resources", "chosen", "next_public_count", "card_ledger", "preview_v1")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def visible_observation(observation):
    require(isinstance(observation, dict), "invalid observation")
    for entity in observation["entities"]:
        if entity.get("side") != "opponent":
            continue
        require(entity.get("kind") not in ("hand_card", "visible_choice"),
                "opponent hidden hand leaked")
        features = entity.get("features", {})
        require(not any(key.startswith("dice_") and key != "dice_count" for key in features),
                "opponent hidden dice leaked")


def game_records(folder):
    folder = Path(folder)
    report_path = folder/"report.json"
    training_path = folder/"training.jsonl"
    agent_path = folder/"agent.jsonl"
    require(report_path.is_file() and training_path.is_file() and agent_path.is_file(),
            f"incomplete MCP game: {folder}")
    report = json.loads(report_path.read_bytes())
    require(report.get("rules") == RULES, f"wrong rules: {folder}")
    agents = report.get("agents", [])
    require(len(agents) == 2 and agents.count("agent") == 1, f"invalid agents: {folder}")
    seat = agents.index("agent")
    require(report.get("winner") in (None, 0, 1), f"invalid winner: {folder}")
    methods = report.get("methods", [])
    require(len(methods) == 2 and all(isinstance(item, dict) for item in methods),
            f"invalid method counts: {folder}")
    expected = sum(methods[seat].values())
    records, steps = [], set()
    for line in training_path.read_bytes().splitlines():
        row = json.loads(line)
        require(row.get("schema") == MCP_SCHEMA and row.get("game_id") == folder.name,
                f"invalid training header: {folder}")
        require(row.get("seat") == seat and type(row.get("step")) is int and row["step"] >= 0,
                f"invalid decision seat or step: {folder}")
        require(row["step"] not in steps, f"duplicate decision step: {folder}")
        steps.add(row["step"])
        observation = row.get("observation")
        require(isinstance(observation, dict), f"invalid observation: {folder}")
        visible_observation(observation)
        moves = observation.get("legal_actions")
        require(isinstance(moves, list) and moves, f"missing legal actions: {folder}")
        action = row.get("action")
        require(type(action) is int and 0 <= action < len(moves) and
                observation.get("chosen") == action, f"invalid chosen action: {folder}")
        require(isinstance(row.get("reason"), str), f"invalid action reason: {folder}")
        if len(moves) > 1:
            require(row["reason"].strip(), f"missing action reason: {folder}")
        for field in ("strategy", "round_plan", "action_sequence_plan"):
            require(isinstance(row.get(field, ""), str), f"invalid {field}: {folder}")
        outcome = .5 if report["winner"] is None else float(report["winner"] == seat)
        record = {key: observation[key] for key in ROW_FIELDS if key in observation}
        record.update(outcome=outcome, imitation_weight=0.)
        record["provenance"] = dict(
            agent="mcp-agent", source="mcp", game=folder.name, seat=seat,
            step=row["step"], opponent=agents[1-seat], deck=report["decks"][seat],
            reason=row["reason"], strategy=row.get("strategy", ""),
            round_plan=row.get("round_plan", ""),
            action_sequence_plan=row.get("action_sequence_plan", ""))
        records.append(record)
    require(len(records) == expected, f"incomplete MCP decisions: {folder}")
    return report, records


def build(folders, out):
    out.mkdir(parents=True, exist_ok=False)
    seen, games, candidates = set(), [], []
    counts, verbs, opponents = Counter(), Counter(), Counter()
    for folder in sorted((Path(item) for item in folders), key=lambda path: path.name):
        require(folder.name not in seen, f"duplicate game directory: {folder.name}")
        report, records = game_records(folder)
        digest = sha256(compact(records).encode()).hexdigest()
        seen.add(folder.name)
        seat = report["agents"].index("agent")
        entry = dict(game=folder.name, source=f"mcp:{folder.name}", decks=report["decks"],
                     rows=len(records), opponent=report["agents"][1-seat],
                     winner=report["winner"], seed=report["seed"], sha256=digest)
        games.append(entry)
        candidates.extend(records)
        for record in records:
            action = record["legal_actions"][record["chosen"]]
            verbs[action["verb"]] += 1
        counts["games"] += 1
        counts["states"] += len(records)
        counts["policy_choices"] += sum(len(row["legal_actions"]) > 1 for row in records)
        counts["forced"] += sum(len(row["legal_actions"]) == 1 for row in records)
        counts["plans"] += sum(bool(row["provenance"]["strategy"]) for row in records)
        counts["round_plans"] += sum(bool(row["provenance"]["round_plan"]) for row in records)
        counts["action_sequence_plans"] += sum(
            bool(row["provenance"]["action_sequence_plan"]) for row in records)
        result = "draw" if report["winner"] is None else (
            "win" if report["winner"] == seat else "loss")
        counts[result] += 1
        opponents[report["agents"][1-seat]] += 1
    require(games, "no MCP games")
    with (out/"candidates.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for row in candidates:
            stream.write(compact(row)+"\n")
    manifest = dict(schema=SCHEMA, source="mcp", role="value/opponent-pool",
                    imitation_weight=0., counts=dict(
                        counts, verbs=dict(sorted(verbs.items())),
                        opponents=dict(sorted(opponents.items()))),
                    games=games)
    (out/"manifest.json").write_text(compact(manifest), "utf8")
    (out/"README.md").write_text(
        "# MCP 对局素材\n\n"
        "本目录由 `nextgen.mcp_archive` 从已完成的 MCP 对局生成。每局只保存行动座位可见的状态、"
        "该座位选择的动作以及 reason、strategy、round_plan 和 action_sequence_plan。"
        "对手隐藏手牌和骰子没有进入候选记录。\n\n"
        "素材角色是价值学习和对手池，`imitation_weight` 为 0。MCP 客户端或模型身份未写入记录，"
        "不能仅凭端口来源把它当作已验证的动作模仿教师。\n", "utf8")
    print(compact(dict(counts=dict(counts), verbs=dict(verbs))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.games, args.out)


if __name__ == "__main__":
    main()
