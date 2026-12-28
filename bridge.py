"""Strict piovium-trace-v1 -> player-relative EntityPolicy rows. No game-state API."""
from collections import Counter
import json
from pathlib import Path

ELEMENTS = ("cryo", "hydro", "pyro", "electro", "anemo", "geo", "dendro", "omni")
VERBS = {"play_card": "play_card", "use_skill": "use_skill", "declare_end": "end_round",
         "switch_active": "switch", "elemental_tuning": "tune"}
OTHER_PHASES = {"switch_hands", "choose_active", "reroll_dice", "select_card", "select_option"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(n, low=0, high=None):
    require(type(n) is int and n >= low and (high is None or n <= high), f"invalid number: {n!r}")
    return n


def element(n):
    return ELEMENTS[integer(n, 1, 8) - 1]


def dice_features(prefix, dice):
    counts = Counter(element(n) for n in dice)
    return {prefix + e: counts[e] for e in ELEMENTS}


def costs(items):
    cost = Counter()
    for part in items:
        # Missing scalar fields are protobuf zeros. Type 0 is unaligned, 8 is aligned.
        cost[integer(part.get("type", 0), 0, 11)] += integer(part.get("count", 0))
    return cost


def dice_cost(cost):
    return sum(cost[i] for i in range(9))


def check_payment(cost, payment, dice):
    # The engine supplies the proposal. Validate it without using the eventual choice.
    paid = Counter(integer(v, 1, 8) for v in payment)
    require(len(payment) == dice_cost(cost) and not (paid - Counter(dice)),
            "missing or unavailable suggested payment")
    for k in range(1, 8):
        used = min(paid[k], cost[k])
        paid[k] -= used
        paid[8] -= cost[k] - used
    require(paid[8] >= 0 and max(paid[k] for k in range(1, 8)) + paid[8] >= cost[8],
            "suggested dice do not meet elemental requirements")


def entities_for(me, other):
    entities, refs = [], {}

    def add(side, kind, ref, obj, features):
        entity = dict(kind=kind, side=side, ref=ref, features=features)
        if obj is not None:
            key = obj["id"]
            require(type(key) is int and key not in refs, "invalid or duplicate instance")
            refs[key] = entity
            entity["card_id"] = integer(obj["definition_id"], 1)
            if "definition_cost" in obj:
                features["cost"] = dice_cost(costs(obj["definition_cost"]))
            if obj.get("variable_name") == "usage":
                features["uses"] = integer(obj.get("variable_value", 0))
        entities.append(entity)

    for side, p in (("self", me), ("opponent", other)):
        team = dict(deck_count=integer(p["pile_count"]), summon_count=len(p.get("summon", [])),
                    support_count=len(p.get("support", [])), status_count=len(p.get("combat_status", [])))
        if side == "self":
            dice = p.get("dice", [])
            team.update(dice_count=len(dice), hand_count=len(p.get("hand_card", [])),
                        **dice_features("dice_", dice))
        else:
            # Never infer counts from hidden arrays. No opponent private zone is enumerated.
            team.update(dice_count=integer(p["dice_count"]), hand_count=integer(p["hand_count"]))
        add(side, "team", side, None, team)
        for i, char in enumerate(p["character"]):
            attached = char.get("entity", [])
            n_equipment = sum(e["type"] == 6 for e in attached)
            aura = char.get("aura", 0)
            require(aura in (0, 1, 2, 3, 4, 7, 113), "unknown aura")
            auras = (1, 7) if aura == 113 else ((aura,) if aura else ())
            f = dict(slot=i, hp=integer(char.get("health", 0)), max_hp=integer(char["max_health"]),
                     energy=integer(char.get("energy", 0)), max_energy=integer(char.get("max_energy", 0)),
                     active=int(char["id"] == p["active_character_id"]), alive=int(not char.get("defeated")),
                     status_count=len(attached)-n_equipment, equipment_count=n_equipment,
                     aura_count=len(auras))
            f.update({"aura_" + e: int(k in auras) for k, e in enumerate(ELEMENTS[:-1], 1)})
            ref = f"{side}/character/{i}"
            add(side, "character", ref, char, f)
            for j, e in enumerate(attached):
                require(e["type"] in (2, 6), "unknown character attachment")
                kind = "equipment" if e["type"] == 6 else "status"
                add(side, kind, f"{ref}/{kind}/{j}", e, dict(slot=i))
        zones = [("combat_status", "status"), ("summon", "summon"), ("support", "support")]
        if side == "self":
            zones.append(("hand_card", "hand_card"))
        for zone, kind in zones:
            for i, e in enumerate(p.get(zone, [])):
                # Combat statuses have no character slot.
                add(side, kind, f"{side}/{zone}/{i}", e, {} if zone == "combat_status" else dict(slot=i))
    return entities, refs


def encode_view(seat, obs, candidates, *, allow_legend=False):
    """Only player-view data enter here. Candidate order is the legal list, not the RPC index."""
    integer(seat, 0, 1)
    require(obs["phase"] == 3 and obs.get("current_turn", 0) == seat and len(obs["player"]) == 2,
            "wrong phase or perspective")
    me, other = obs["player"][seat], obs["player"][1-seat]
    require(not ({"hand_card", "dice", "initiative_skill"} & other.keys()), "opponent private field")
    require("pile_card" not in me and "pile_card" not in other, "private pile")
    entities, refs = entities_for(me, other)

    def find(key, kind=None, definition=None):
        require(type(key) is int and key in refs, "unresolved or private reference")
        entity = refs[key]
        if kind:
            require(entity["side"] == "self" and entity["kind"] == kind, "invalid source/destination")
        if definition is not None:
            require(entity["card_id"] == definition, "definition differs from visible entity")
        return entity

    active = find(me["active_character_id"], "character")
    actions, indices = [], set()
    for candidate in candidates:
        index = integer(candidate["engine_index"])
        require(index not in indices, "duplicate engine index")
        indices.add(index)
        raw = candidate["action"]
        kinds = VERBS.keys() & raw.keys()
        require(len(kinds) == 1 and raw.get("validity", 0) == 0 and "preview" not in raw,
                "invalid action or preview")
        kind = next(iter(kinds))
        data = raw[kind]
        cost = costs(raw.get("required_cost", []))
        payment = raw.get("auto_selected_dice", [])
        check_payment(cost, payment, me.get("dice", []))
        fixed = [k for k in range(1, 8) if cost[k]]
        require(len(fixed) <= 1, "unsupported mixed-element cost")
        if cost[10]:
            # The nextgen card vector carries the Legend requirement. It costs no dice itself.
            require(allow_legend and kind == "play_card" and cost[10] == 1 and
                    any(c["id"] == data["card_id"] and costs(c.get("definition_cost", []))[10] == 1
                        for c in me.get("hand_card", [])), "unsupported or inconsistent legend cost")
        f = dict(dice_cost=dice_cost(cost), same_cost=cost[8], any_cost=cost[0], energy_cost=cost[9],
                 fast=int(bool(raw.get("is_fast"))), elemental_cost=sum(cost[k] for k in fixed),
                 payment_count=len(payment), **dice_features("payment_", payment))
        action = dict(verb=VERBS[kind], features=f)
        if cost[11]:  # Engine-managed resource; preserve the checkpoint feature layout.
            action["special_energy_cost"] = cost[11]
        if fixed:
            action["element"] = element(fixed[0])
        targets = [find(t)["ref"] for t in data.get("target_ids", [])]
        if kind == "play_card":
            source = find(data["card_id"], "hand_card", data["card_definition_id"])
            action.update(source=source["ref"], action_id=f"card/{source['card_id']}")
        elif kind == "use_skill":
            skill = integer(data["skill_definition_id"], 1)
            action.update(source=active["ref"], action_id=f"skill/{skill}")
            if "main_damage_target_id" in data:
                main = find(data["main_damage_target_id"])["ref"]
                if main not in targets:
                    targets.append(main)
        elif kind == "switch_active":
            action["source"] = active["ref"]
            targets = [find(data["character_id"], "character", data["character_definition_id"])["ref"]]
        elif kind == "elemental_tuning":
            source = find(data["removed_card_id"], "hand_card")
            require(len(payment) == 1 and (data.get("allow_tuning_any_dice") or
                    payment[0] not in (8, data["target_dice"])), "invalid tuning payment")
            action.update(source=source["ref"], element=element(data["target_dice"]))
            if data.get("allow_tuning_any_dice"):
                action["allow_tuning_any_dice"] = True
        if targets:
            action["target"] = targets[0]
            if len(targets) > 1:
                action["extra_targets"] = targets[1:]
        actions.append(action)
    require(actions, "no legal actions")
    verbs = {a["verb"] for a in actions}
    global_features = dict(round=integer(obs["round_number"], 1), own_turn=1,
                           opp_ended_round=int(bool(other.get("declared_end"))),
                           can_switch=int("switch" in verbs), can_skill=int("use_skill" in verbs),
                           can_play=int("play_card" in verbs))
    return {"phase": "action", "global": global_features, "entities": entities, "legal_actions": actions}


def response_for(candidates, position):
    """Translate a model prediction back to the original RPC action and its proposed payment."""
    selected = candidates[integer(position, 0, len(candidates)-1)]
    return dict(chosen_action_index=selected["engine_index"],
                used_dice=list(selected["action"].get("auto_selected_dice", [])))


def convert(game, *, allow_legend=False):
    require(game["schema"] == "piovium-trace-v1" and game["rules"] == "v7.2.0"
            and game["package"] == game["engine"]
            and game["engine"] in ("0.22.1", "0.23.0"), "unsupported trace")
    winner = game["winner"]
    if winner is not None:
        integer(winner, 0, 1)
    rows = []
    for step in game["trace"]:
        if step["kind"] in OTHER_PHASES:
            continue
        require(step["kind"] == "action", "unknown decision type")
        row = encode_view(step["seat"], step["observation"], step["candidates"], allow_legend=allow_legend)
        response = response_for(step["candidates"], step["chosen"])
        require(response["chosen_action_index"] == step["chosen_engine_index"], "wrong chosen index")
        require(Counter(response["used_dice"]) == Counter(step["used_dice"]), "payment differs from log")
        row.update(chosen=step["chosen"], outcome=0.5 if winner is None else float(step["seat"] == winner))
        rows.append(row)
    require(len(rows) == game["action_count"] and rows, "action count mismatch")
    return rows


def export(source: Path, target: Path):
    rows = convert(json.loads(source.read_text(encoding="utf-8")))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.target)
