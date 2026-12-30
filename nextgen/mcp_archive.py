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
              "resources", "chosen", "next_public_count", "card_ledger", "preview_v1",
              "own_modifiers", "card_details", "decision_context", "planning", "planning_targets", "state_costs")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def visible_observation(observation):
    require(isinstance(observation, dict), "invalid observation")
    if "decision_context" in observation:
        ctx = observation["decision_context"]
        require(isinstance(ctx, dict) and set(ctx) == {"engine_phase", "turn_is_self", "self_ended"}
                and type(ctx["engine_phase"]) is int and 0 <= ctx["engine_phase"] <= 4
                and type(ctx["turn_is_self"]) is bool and type(ctx["self_ended"]) is bool,
                "invalid decision context")
    for entity in observation["entities"]:
        if entity.get("side") != "opponent":
            continue
        require(entity.get("kind") not in ("hand_card", "visible_choice"),
                "opponent hidden hand leaked")
        features = entity.get("features", {})
        require(not any((key.startswith("dice_") and key != "dice_count")
                        or key in ("on_dice", "off_dice", "dice") for key in features),
                "opponent hidden dice leaked")
    visible = {e["ref"] for e in observation["entities"] if e["kind"] != "team"}
    owners = {e["ref"]: e["kind"] for e in observation["entities"] if e["side"] == "self"}
    for item in observation.get("state_costs", []):
        require(isinstance(item, list) and len(item) == 2, "invalid state cost")
        key, cost = item
        require((type(key) is int and 0 < key < 2**31) or
                (isinstance(key, str) and owners.get(key) == "hand_card"), "invalid cost owner")
        require(cost is None or (isinstance(cost, list) and len(cost) == 12
                and all(type(v) is int and 0 <= v < 2**31 for v in cost)), "invalid definition cost")
    for item in observation.get("planning", []):
        require(isinstance(item, list) and len(item) == 5, "invalid planning record")
        kind, key, status, flag, cost = item
        require((kind == "use_skill" and type(key) is int and 0 < key < 2**31)
                or (isinstance(key,str) and (
                    (kind == "switch_active" and owners.get(key) == "character")
                    or (kind in ("play_card","elemental_tuning") and owners.get(key) == "hand_card"))),
                "invalid planning source")
        require(type(status) is int and 0 <= status <= 6 and type(flag) is bool
                and isinstance(cost,list) and len(cost) == 12
                and all(type(v) is int and 0 <= v < 2**31 for v in cost), "invalid planning info")
    for link in observation.get("planning_targets", []):
        require(isinstance(link, list) and len(link) == 2, "invalid planning link")
        index, slots = link
        require(type(index) is int and 0 <= index < len(observation.get("planning", []))
                and observation["planning"][index][0] in ("play_card", "use_skill")
                and isinstance(slots, list) and slots
                and all(isinstance(ref, str) and ref in visible for ref in slots), "invalid public target")
    for resource in observation.get("resources", []):
        require(resource["owner"] in visible, "hidden resource owner")
    for entry in observation.get("card_ledger", {}).get("cards", []):
        require(len(entry) == 6 and entry[0] in (0, 1) and
                (not entry[0] or (entry[3] > 0 and not any(entry[i] for i in (2, 4, 5)))),
                "private opponent ledger")

    def validate_mods(mods):
        require(isinstance(mods, list), "invalid attachments")
        for mod in mods:
            require(isinstance(mod, dict) and mod.keys() <= {"id", "count"} and
                    type(mod.get("id")) is int and mod["id"] > 0 and
                    type(mod.get("count", 1)) is int and 0 <= mod.get("count", 1) <= 2**31-1,
                    "invalid attachment")

    for ref, detail in observation.get("card_details", {}).items():
        require(ref in visible and isinstance(detail, dict) and detail.keys() <= {"mods", "per_round", "counters", "quote", "attachment_counters", "tags", "equipment"}
                and type(detail.get("per_round", False)) is bool, "invalid attachment owner or detail")
        for field in ("tags", "equipment"):
            if field in detail:
                require(type(detail[field]) is int and 0 <= detail[field] < 2**32, "invalid entity flag")
        if "quote" in detail:
            q = detail["quote"]
            require(ref.startswith("self/hand_card/") and isinstance(q, dict)
                    and set(q) == {"cost", "playable"} and type(q["playable"]) is bool
                    and isinstance(q["cost"], list) and len(q["cost"]) == 12
                    and all(type(v) is int and 0 <= v < 2**31 for v in q["cost"]), "invalid hand quote")
        if "counters" in detail:
            from .features import DESCRIPTION_KEYS
            counters = detail["counters"]
            require(isinstance(counters, dict) and counters.keys() <= DESCRIPTION_KEYS and
                    all(type(v) is int and 0 <= v < 10**9 for v in counters.values()), "invalid card counters")
        validate_mods(detail.get("mods", []))
        if "attachment_counters" in detail:
            from .features import DESCRIPTION_KEYS
            nested = detail["attachment_counters"]
            require(isinstance(nested, list) and len(nested) == len(detail.get("mods", []))
                    and all(isinstance(c,dict) and c.keys() <= DESCRIPTION_KEYS and
                            all(type(v) is int and 0 <= v < 10**9 for v in c.values()) for c in nested),
                    "invalid attachment counters")
    if "own_modifiers" in observation:
        native = observation["own_modifiers"]
        slots = [e["features"]["slot"] for e in observation["entities"]
                 if e["side"] == "self" and e["kind"] == "hand_card"]
        require(isinstance(native, list) and sorted(slots) == list(range(len(native))),
                "hand attachment slot mismatch")
        for i, mods in enumerate(native):
            validate_mods(mods)
            detail = observation.get("card_details", {}).get(f"self/hand_card/{i}", {})
            require(detail.get("mods", mods) == mods, "conflicting hand attachments")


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
