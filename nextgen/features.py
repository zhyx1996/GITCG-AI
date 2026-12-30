"""No global state or opponent decision trace is passed to tensorization."""
from collections import deque
from hashlib import blake2b
import json
from pathlib import Path

import torch

from bridge import costs, convert, encode_view, require
from legacy.model import AF, VERBS, collate as base_collate, numeric
from .history import KINDS as EVENT_TYPES, opponent_tokens
from .catalog import TEXT, STRUCT, RULES

WINDOW = 32
DESCRIPTION_KEYS = {"[GCG_TOKEN_COUNTER]", "[GCG_TOKEN_COUNTER_2]", "[GCG_TOKEN_SHIELD]", "[T]"}
RESOURCE_DIM = 32
SPECIAL = {"fightingSpirit": (6, 3, "skill/13153"),
           "serpentsSubtlety": (7, 2, "skill/11163")}
SEED_DIR = Path(__file__).resolve().parents[1] / "baseline" / "generated"


def card_details(obs, seat):
    """Only inspect cards in visible zones. Never traverse deck or enemy hand."""
    out = {}
    def counters_for(item):
        result = {}
        for key, value in item.get("description_dictionary", {}).items():
            text = str(value)
            if key in DESCRIPTION_KEYS and text.isascii() and text.isdecimal() and len(text) <= 9:
                result[key] = int(text)
        return result

    def add(ref, card):
        mods = [dict(id=m["definition_id"], count=m.get("variable_value", 1))
                for m in card.get("attachment", []) if m.get("definition_id")]
        counters = counters_for(card)
        nested = [counters_for(m) for m in card.get("attachment", []) if m.get("definition_id")]
        flags = {k: card[k] for k in ("tags", "equipment") if k in card}
        if mods or counters or flags or card.get("has_usage_per_round"):
            out[ref] = dict(**flags, mods=mods, per_round=bool(card.get("has_usage_per_round")))
            if any(nested):
                out[ref]["attachment_counters"] = nested
            if counters:
                out[ref]["counters"] = counters
    for side, player in (("self", obs["player"][seat]), ("opponent", obs["player"][1-seat])):
        for i, char in enumerate(player.get("character", [])):
            if char.get("tags"):
                out[f"{side}/character/{i}"] = dict(tags=char["tags"])
            for j, card in enumerate(char.get("entity", [])):
                kind = "equipment" if card["type"] == 6 else "status"
                add(f"{side}/character/{i}/{kind}/{j}", card)
        for zone in ("support", "summon", "combat_status", "hand_card"):
            if side == "opponent" and zone == "hand_card":
                continue
            for i, card in enumerate(player.get(zone, [])):
                add(f"{side}/{zone}/{i}", card)
    return out


def state_costs(own):
    """Definition costs from the seat snapshot alone. Never infer a payable price."""
    result = []
    for zone in ("hand_card", "initiative_skill"):
        for i, item in enumerate(own.get(zone, ())):
            key = f"self/hand_card/{i}" if zone == "hand_card" else item["definition_id"]
            # Missing repeated fields can mean either empty or unreported.
            parts = item.get("definition_cost")
            counts = costs(parts or ())
            result.append([key, [counts[k] for k in range(12)] if parts is not None else None])
    return result


def request_cost(action):
    cost = [0] * 12
    for part in action.required_cost:
        require(0 <= part.type < len(cost) and part.count >= 0, "invalid quoted cost")
        cost[part.type] += part.count
    return tuple(cost)


def planning_info(request, own, *, visible=None, targets=None):
    """Seat-visible availability only. Bind public targets by slot. Never retain raw IDs or previews."""
    hands = {c["id"]: f"self/hand_card/{i}" for i,c in enumerate(own.get("hand_card", []))}
    chars = {c["id"]: f"self/character/{i}" for i,c in enumerate(own["character"])}
    records = set()
    links = set()
    for a in request.action:
        kind = a.WhichOneof("action")
        if kind == "play_card":
            key = hands.get(a.play_card.card_id)
            flag = a.play_card.will_be_effectless
        elif kind == "elemental_tuning":
            key = hands.get(a.elemental_tuning.removed_card_id)
            flag = a.elemental_tuning.allow_tuning_any_dice
        elif kind == "switch_active":
            key = chars.get(a.switch_active.character_id)
            flag = a.is_fast
        elif kind == "use_skill":
            key = a.use_skill.skill_definition_id
            flag = a.is_fast
        else:
            continue
        if key and 0 <= a.validity <= 6:
            record = (kind, key, a.validity, flag, request_cost(a))
            records.add(record)
            if visible and kind in ("play_card", "use_skill"):
                ids = getattr(a, kind).target_ids
                if ids and all(x in visible for x in ids):
                    links.add((record, tuple(visible[x]["ref"] for x in ids)))
    ordered = sorted(records)
    if targets is not None:
        indices = {r: i for i, r in enumerate(ordered)}
        targets.extend([indices[r], list(slots)] for r, slots in sorted(links))
    return [[kind,key,status,flag,list(cost)] for kind,key,status,flag,cost in ordered]


def hand_quotes(request, own, details):
    """Current decision only. No unavailable action, target or preview enters the policy."""
    from gitcg.proto.rpc_pb2 import ACTION_VALIDITY_VALID, ACTION_VALIDITY_NO_DICE
    quotes = {}
    for action in request.action:
        if not action.HasField("play_card") or action.validity not in (
                ACTION_VALIDITY_VALID, ACTION_VALIDITY_NO_DICE):
            continue
        card = action.play_card
        key = (card.card_id, card.card_definition_id)
        quotes.setdefault(key, set()).add((request_cost(action), action.validity == ACTION_VALIDITY_VALID))
    for slot, card in enumerate(own.get("hand_card", [])):
        variants = quotes.get((card["id"], card["definition_id"]))
        # Different target prices cannot be collapsed into a single card price.
        if variants and len(variants) == 1:
            cost, playable = next(iter(variants))
            detail = details.setdefault(f"self/hand_card/{slot}", {})
            detail["quote"] = dict(cost=list(cost), playable=playable)


def visible_resources(obs, seat):
    """Bind only visible variables to the same relative slots as bridge.entities_for."""
    result = []

    def add(entity, owner):
        name = entity.get("variable_name")
        if name:
            result.append(dict(owner=owner, name=name, value=entity.get("variable_value", 0)))

    for side, p in (("self", obs["player"][seat]), ("opponent", obs["player"][1-seat])):
        for i, char in enumerate(p["character"]):
            name = char.get("special_energy_name")
            if name:
                resource = dict(owner=f"{side}/character/{i}", name=name,
                                value=char.get("energy", 0), special=True)
                if name in SPECIAL:
                    cap, threshold, skill = SPECIAL[name]
                    resource.update(cap=cap, threshold=threshold, consume_all_skill=skill)
                result.append(resource)
            for j, e in enumerate(char.get("entity", [])):
                kind = "equipment" if e["type"] == 6 else "status"
                add(e, f"{side}/character/{i}/{kind}/{j}")
        for zone in ("support", "combat_status", "summon"):
            for i, e in enumerate(p.get(zone, [])):
                add(e, f"{side}/{zone}/{i}")
    return result


def memory_event(row, chosen):
    a = row["legal_actions"][chosen]
    ids = {e["ref"]: e.get("card_id") for e in row["entities"]}
    return dict(verb=a["verb"], features=a["features"], action=a.get("action_id"),
                source=ids.get(a.get("source")), target=ids.get(a.get("target")))


def observe(seat, obs, candidates, history):
    row = encode_view(seat, obs, candidates, allow_legend=True)
    row["decision_context"] = dict(engine_phase=obs["phase"],
                                   turn_is_self=obs.get("current_turn", 0) == seat,
                                   self_ended=bool(obs["player"][seat].get("declared_end")))
    row.update(state_costs=state_costs(obs["player"][seat]), card_details=card_details(obs, seat), history=list(history)[-WINDOW:], resources=visible_resources(obs, seat))
    return row


def from_game(game):
    # Validate local choice indices and labels before using any past action.
    rows = convert(game, allow_legend=True)
    steps = [x for x in game["trace"] if x["kind"] == "action"]
    past = [deque(maxlen=WINDOW), deque(maxlen=WINDOW)]
    last = [None, None]
    for row, step in zip(rows, steps, strict=True):
        seat = step["seat"]
        obs = step["observation"]
        row["history"] = list(past[seat])
        row["resources"] = visible_resources(obs, seat)
        row["state_costs"] = state_costs(obs["player"][seat])
        row["card_details"] = card_details(obs, seat)
        past[seat].append(memory_event(row, row["chosen"]))
        # Auxiliary target is the public hand count at this seat's NEXT decision.
        # No private opponent labels. Last decision of each seat has no target.
        if last[seat] is not None:
            last[seat]["next_public_count"] = obs["player"][1-seat]["hand_count"]
        last[seat] = row
    return rows


def fixture(seed):
    return json.loads((SEED_DIR / f"seed-{seed}.json").read_bytes())


def split_games(games, held_ids):
    """Group whole games by card presence. Deck lists are used only at the split boundary."""
    train, test = [], []
    for game in games:
        require(game["rules"] == RULES, "wrong version")
        ids = {k for d in game["decks"] for k in d["characters"] + d["cards"]}
        for r in convert(game, allow_legend=True):
            ids.update(x["card_id"] for x in r["entities"] if "card_id" in x)
            ids.update(int(a["action_id"].split("/")[-1]) for a in r["legal_actions"] if "action_id" in a)
        (test if ids & held_ids else train).append(game)
    require(train and test, "whole-card split needs both included and excluded games")
    return train, test


def resource_features(r):
    # Stable code for an open set of resource names, plus amount and optional cap.
    # Does not require adding a new learned input column per resource.
    require(isinstance(r["name"], str) and r["name"], "invalid resource name")
    code = blake2b(r["name"].encode(), digest_size=RESOURCE_DIM-4).digest()
    values = [r.get("value"), r.get("cap")]
    require(all(x is None or type(x) in (float, int) for x in values), "invalid resource")
    return [v/127.5-1 for v in code] + [x or 0 for x in values] + [x is not None for x in values]


def action_resource(action, specials):
    cost = action.get("special_energy_cost", 0)
    if not cost:
        return None
    resource = specials.get(action.get("source"), {})
    consume_all = bool(resource.get("consume_all_skill") and
                       resource["consume_all_skill"] == action.get("action_id"))
    code = resource_features(dict(name=resource.get("name", "special_energy")))[:-4]
    return code + [cost, resource["value"] if consume_all else cost, int(consume_all), 1]


def resource_tokens(row):
    for resource in row["resources"]:
        yield resource
        if "threshold" in resource:
            yield dict(owner=resource["owner"], name=resource["name"] + "/threshold",
                       value=resource["threshold"], cap=resource.get("cap"))


def batch(rows, catalog, *, indexed=False, state_only=False):
    # Legacy numeric masks and relative references only. No ID embedding table.
    out = base_collate(rows, {}, state_only=state_only)
    out["enc"][:, :, 3] = 0
    out["act"][:, :, 4] = 0
    b, e = out["enc_keep"].shape
    a = out["act_keep"].size(1)
    t = 1 + max((len(x.get("extra_targets", [])) for r in rows for x in r["legal_actions"]), default=0)
    h = max(1, max(len(r["history"]) for r in rows))
    resources = [list(resource_tokens(row)) for row in rows]
    u = max(1, max(map(len, resources)))
    require(h <= WINDOW, "history too long")
    d = 1 if indexed else TEXT + STRUCT
    lookup = catalog.position if indexed else catalog.lookup
    logs = [opponent_tokens(row) for row in rows]
    n = max(map(len, logs))
    out.update(opp_kind=torch.zeros(b, n, dtype=torch.long), opp_card=torch.zeros(b, n, d),
               entity_card=torch.zeros(b, e, d), move_card=torch.zeros(b, a, d),
               targets=torch.zeros(b, a, t, dtype=torch.long),
               hist_verb=torch.zeros(b, h, dtype=torch.long), hist_cards=torch.zeros(b, h, 3, d),
               hist_num=torch.zeros(b, h, 2*len(AF)), res_num=torch.zeros(b, u, RESOURCE_DIM),
               res_owner=torch.zeros(b, u, dtype=torch.long),
               act_resource=torch.zeros(b, a, RESOURCE_DIM))
    for i, row in enumerate(rows):
        for j, (kind, key) in enumerate(logs[i]):
            out["opp_kind"][i, j] = EVENT_TYPES.index(kind)
            if key is not None:
                out["opp_card"][i, j] = lookup(key)
        refs = {}
        for j, obj in enumerate(row["entities"], 1):
            refs[obj["ref"]] = j
            out["entity_card"][i, j] = lookup(obj.get("card_id"))
        specials = {r["owner"]: r for r in row["resources"] if r.get("special")}
        for j, act in enumerate(row["legal_actions"]):
            fee = action_resource(act, specials)
            if fee is not None:
                out["act_resource"][i, j] = torch.tensor(fee)
            out["move_card"][i, j] = lookup(act.get("action_id"))
            extra = act.get("extra_targets", [])
            require(not extra or act.get("target"), "missing first target")
            for k, ref in enumerate(([act["target"]] if act.get("target") else []) + extra):
                require(ref in refs, "unknown target")
                out["targets"][i, j, k] = refs[ref]
        for j, event in enumerate(reversed(row["history"])):
            out["hist_verb"][i, j] = VERBS.index(event["verb"]) + 1
            out["hist_num"][i, j] = torch.tensor(numeric(event, AF))
            for k, role in enumerate(("action", "source", "target")):
                out["hist_cards"][i, j, k] = lookup(event[role])
        for j, r in enumerate(resources[i]):
            require(r["owner"] in refs, "unknown resource owner")
            out["res_owner"][i, j] = refs[r["owner"]]
            out["res_num"][i, j] = torch.tensor(resource_features(r))
    return out
