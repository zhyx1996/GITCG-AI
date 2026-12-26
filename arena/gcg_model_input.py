"""Turn captured player-view GCG state into a V2 model row.

The data path is intentionally separated into explicit stages::

    sidecar JSONL -> Board -> gcg-context-v1 -> visible-v1 -> V2 row

``context_to_row`` is the lossless path used by live capture.  It consumes the
normalised protocol context and only projects information that the viewing
player can observe.  ``visible_to_row`` remains available for older callers
that only persisted ``visible-v1``.  Neither path reads a raw packet or invents
an opponent hand card, die face, or legal action.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

from .protocol_input import FACES
from .visible_snapshot import PUBLIC

_ELEMENT_NAMES = tuple(FACES[:7])
_DICE_NAMES = _ELEMENT_NAMES + ("omni",)
_EF_KINDS = {
    "team", "character", "hand_card", "support", "summon",
    "status", "equipment",
}
_MODEL_PHASES = {
    "mulligan": "mulligan",
    "start": "mulligan",
    "draw": "mulligan",
    "switch_hands": "mulligan",
    "choose_active": "choose_active",
    "dice": "roll",
    "reroll_dice": "roll",
    "roll": "roll",
    "pre_main": "action",
    "action": "action",
    "end": "end",
    "fin": "end",
    "die": "forced_switch",
    "forced_switch": "forced_switch",
    "select_card": "choice",
    # Card-discovery prompts are a choice phase.  Treating them as a normal
    # action phase can make a live client offer the wrong action mask.
    "discover": "choice",
    "choice": "choice",
}
_TOKEN_FIELDS = {
    1: "hp",
    2: "max_hp",
    4: "energy",
    5: "max_energy",
    6: "round_count",
    7: "shield",
    8: "life",
    9: "aura_cryo",
    10: "aura_hydro",
    11: "aura_pyro",
    12: "aura_electro",
    13: "aura_geo",
    14: "aura_dendro",
    15: "aura_anemo",
    16: "counter",
    27: "nightsoul",
    28: "special_energy",
    29: "max_special_energy",
    30: "skirk_special_energy",
    31: "max_skirk_special_energy",
}
_SPECIAL_RESOURCES = {
    28: ("fightingSpirit", 29, 3, "skill/13153"),
    30: ("serpentsSubtlety", 31, 2, "skill/11163"),
}
_STANDARD_TOKEN_KEYS = {1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15}
_META_TOKEN_KEYS = {1024, 1025}


def _finite(value: Any) -> int | float:
    if type(value) not in (int, float, bool):
        raise ValueError(f"non-numeric visible feature: {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite visible feature: {value!r}")
    return value


def _uint(value: Any, field: str) -> int:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def _features(source: dict[str, Any], keys: tuple[str, ...] | list[str]) -> dict[str, int | float]:
    result = {}
    for key in keys:
        if key in source:
            result[key] = _finite(source[key])
    return result


def _model_phase(value: Any) -> str:
    # Visible projections from the simulator already use legacy names.  Live
    # protocol snapshots use the names emitted by protocol_input.context().
    if value in _MODEL_PHASES:
        return _MODEL_PHASES[value]
    if isinstance(value, str) and value:
        # A future protocol phase should not make state-only inference fail.
        # The original value is retained in _capture_meta for auditability.
        return "action"
    raise ValueError(f"missing or invalid phase: {value!r}")


def _token_values(tokens: dict[str, Any] | None) -> dict[int, int]:
    """Read numeric wire tokens, ignoring duplicate human-readable aliases."""
    result: dict[int, int] = {}
    for raw_key, raw_value in (tokens or {}).items():
        if not isinstance(raw_key, str) or not raw_key.isdigit():
            continue
        key = int(raw_key)
        if key in _TOKEN_FIELDS:
            # context() stores normalised aliases alongside wire keys.  When
            # both exist, the numeric key is authoritative.
            result[key] = _uint(raw_value, f"token {key}")
    return result


@lru_cache(maxsize=1)
def _catalog():
    """Load the frozen card table only when an attached card must be typed."""
    try:
        from nextgen.catalog import Catalog
        return Catalog()
    except (FileNotFoundError, OSError, ValueError):
        return None


def _attachment_kind(card_id: int | None) -> str:
    """Classify an attached entity without guessing from player identity.

    The frozen 7.2 catalogue provides the authoritative action-card kind.
    Live 7.3 cards absent from that catalogue fall back to the stable Piovium
    definition-number convention for equipment; every other attachment is a
    character status.  Tokens are preserved either way.
    """
    if card_id is None:
        return "status"
    catalog = _catalog()
    if catalog is not None:
        position = catalog.position(card_id)
        if position:
            from nextgen.catalog import KINDS, TEXT
            structured = catalog.features[position, TEXT:]
            kinds = structured[1:1 + len(KINDS)]
            if bool(kinds[KINDS.index("equipment")]):
                return "equipment"
            if bool(kinds[KINDS.index("status")]) or bool(
                    kinds[KINDS.index("combatStatus")]):
                return "status"
    return "equipment" if 312000 <= card_id < 313000 else "status"


def _token_features(tokens: dict[int, int], kind: str) -> dict[str, int | float]:
    features: dict[str, int | float] = {}
    if kind == "character":
        for wire, wire_key in (("hp", 1), ("max_hp", 2), ("energy", 4),
                               ("max_energy", 5), ("shield", 7)):
            if wire_key in tokens:
                features[wire] = tokens[wire_key]
        auras = 0
        for index, element in enumerate(_ELEMENT_NAMES, 9):
            present = int(tokens.get(index, 0) > 0)
            features["aura_" + element] = present
            auras += present
        if "hp" in features:
            features["alive"] = int(features["hp"] > 0)
        features["aura_count"] = auras
        return features
    if 7 in tokens:
        features["shield"] = tokens[7]
    if 8 in tokens:
        features["uses"] = tokens[8]
    if 16 in tokens:
        features["stacks"] = tokens[16]
    return features


def _resource(
    owner: str,
    name: str,
    value: int,
    *,
    cap: int | None = None,
    threshold: int | None = None,
    consume_all_skill: str | None = None,
    special: bool = False,
) -> dict[str, Any]:
    item: dict[str, Any] = dict(owner=owner, name=name, value=value)
    if special:
        item["special"] = True
    if cap is not None:
        item["cap"] = cap
    if threshold is not None:
        item["threshold"] = threshold
    if consume_all_skill is not None:
        item["consume_all_skill"] = consume_all_skill
    return item


def _tokens_to_resources(owner: str, tokens: dict[int, int]) -> list[dict[str, Any]]:
    """Keep the open-ended token vocabulary as resources, not fixed columns."""
    result: list[dict[str, Any]] = []
    consumed_as_cap: set[int] = set()
    for key, (name, cap_key, threshold, skill) in _SPECIAL_RESOURCES.items():
        if key not in tokens:
            continue
        cap = tokens.get(cap_key)
        if cap is not None:
            consumed_as_cap.add(cap_key)
        result.append(_resource(owner, name, tokens[key], cap=cap,
                                threshold=threshold,
                                consume_all_skill=skill, special=True))
    names = {
        6: "duration",
        7: "shield",
        8: "usage",
        16: "counter",
        27: "nightsoul",
    }
    for key in sorted(tokens):
        if key in _STANDARD_TOKEN_KEYS or key in _META_TOKEN_KEYS:
            continue
        if key in (28, 29, 30, 31) or key in consumed_as_cap:
            continue
        result.append(_resource(owner, names.get(key, f"token_{key}"), tokens[key]))
    return result


def _team(side: str, item: dict[str, Any]) -> dict[str, Any]:
    # visible-v1 already redacts opponent dice identities. Keep only the public
    # count on the opponent team even if a caller passed a hand-built row.
    keys = list(PUBLIC["team"])
    if side == "self":
        keys += ["dice_" + face for face in _DICE_NAMES]
    return {
        "side": side,
        "kind": "team",
        "ref": side,
        "features": _features(item.get("features", {}), keys),
    }


def _entity(side: str, item: dict[str, Any], index: int, *,
            ref: str | None = None) -> dict[str, Any]:
    kind = item.get("kind")
    if kind not in _EF_KINDS or kind == "team":
        raise ValueError(f"unsupported visible entity kind: {kind!r}")
    # ``visible_snapshot`` treats own hand cards as a deliberately small
    # public schema, while the shared PUBLIC table only lists board entities.
    # Keep the same rule here so a live board can be converted without a
    # KeyError and without exposing opponent hand identities.
    keys = ["slot", "cost"] if kind == "hand_card" else PUBLIC[kind]
    features = _features(item.get("features", {}), keys)
    features.setdefault("slot", index if kind not in ("status", "equipment") else 0)
    result = dict(side=side, kind=kind,
                  ref=ref or f"{side}/{kind}/{index}", features=features)
    # Own hand-card identities are visible and are needed by the policy.  The
    # opponent-hand branch is rejected below before it can expose an ID.
    if item.get("card_id") is not None:
        card_id = _uint(item["card_id"], "card_id")
        if card_id <= 0:
            raise ValueError(f"invalid visible card_id: {card_id!r}")
        result["card_id"] = card_id
    if kind == "hand_card" and side == "opponent":
        raise ValueError("opponent hand identity is not visible")
    return result


def _character(side: str, item: dict[str, Any], index: int) -> dict[str, Any]:
    features = _features(item.get("features", {}), PUBLIC["character"])
    features["slot"] = int(features.get("slot", index))
    result = dict(side=side, kind="character", ref=f"{side}/character/{index}",
                  features=features)
    if item.get("card_id") is not None:
        card_id = _uint(item["card_id"], "card_id")
        if card_id <= 0:
            raise ValueError(f"invalid visible card_id: {card_id!r}")
        result["card_id"] = card_id
    return result


def _attach(side: str, character_ref: str, item: dict[str, Any], kind: str,
            index: int, slot: int) -> dict[str, Any]:
    features = _features(item.get("features", {}), PUBLIC[kind])
    features.setdefault("slot", slot)
    result = dict(side=side, kind=kind,
                  ref=f"{character_ref}/{kind}/{index}", features=features)
    if item.get("card_id") is not None:
        card_id = _uint(item["card_id"], "card_id")
        if card_id <= 0:
            raise ValueError(f"invalid visible card_id: {card_id!r}")
        result["card_id"] = card_id
    return result


def _team_from_context(side: str, data: dict[str, Any]) -> dict[str, Any]:
    features: dict[str, int | float] = {
        "deck_count": _uint(data.get("deck_count", 0), "deck_count"),
        "dice_count": _uint(data.get("dice_count", 0), "dice_count"),
        "hand_count": _uint(data.get("hand_count", 0), "hand_count"),
        "summon_count": len(data.get("summons", [])),
        "support_count": len(data.get("supports", [])),
        "status_count": len(data.get("statuses", [])),
    }
    if side == "self":
        faces = [_uint(face, "die face") for face in data.get("dice", [])]
        if any(face not in range(1, 9) for face in faces):
            raise ValueError("invalid own die face")
        for index, element in enumerate(_DICE_NAMES, 1):
            features["dice_" + element] = faces.count(index)
    return {
        "side": side,
        "kind": "team",
        "ref": side,
        "features": features,
    }


def _context_card(item: dict[str, Any], side: str, kind: str,
                  ref: str, *, slot: int | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shown = bool(item.get("shown", False))
    card_id_value = item.get("card_id")
    card_id = None if card_id_value is None else _uint(card_id_value, "card_id")
    if card_id == 0:
        card_id = None
    if not shown:
        card_id = None
    tokens = _token_values(item.get("tokens")) if shown or side == "self" else {}
    features = _token_features(tokens, kind)
    if slot is not None:
        features["slot"] = slot
    entity: dict[str, Any] = {
        "side": side,
        "kind": kind,
        "ref": ref,
        "features": features,
    }
    if kind == "character":
        features["active"] = int(bool(item.get("active", False)))
    if card_id is not None and (kind != "hand_card" or side == "self"):
        entity["card_id"] = card_id
    resources = (_tokens_to_resources(ref, tokens)
                 if shown or side == "self" else [])
    return entity, resources


def context_to_row(
    record: dict[str, Any],
    *,
    legal_actions: list[dict[str, Any]] | None = None,
    card_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project ``gcg-context-v1`` into a player-visible V2 input row.

    The context is allowed to contain every field delivered by the client.
    This function is the security boundary for the model: opponent hand
    identities and opponent die faces never enter the returned row.
    """
    if record.get("schema") != "gcg-context-v1":
        wrapped = record.get("context")
        if isinstance(wrapped, dict):
            record = wrapped
    if record.get("schema") != "gcg-context-v1":
        raise ValueError("expected gcg-context-v1")
    if "self" not in record or "opponent" not in record:
        raise ValueError("context is missing a player seat")

    protocol_phase = record.get("phase")
    row: dict[str, Any] = {
        "phase": _model_phase(protocol_phase),
        "global": {},
        "entities": [],
        "legal_actions": list(legal_actions or []),
        "resources": [],
        "history": [],
        "public_history": None,
    }
    for key in ("round", "own_turn"):
        if key in record:
            row["global"][key] = _finite(record[key])
    opponent = record["opponent"]
    if "ended_round" in opponent:
        row["global"]["opp_ended_round"] = int(bool(opponent["ended_round"]))

    for side in ("self", "opponent"):
        data = record[side]
        if not isinstance(data, dict):
            raise ValueError(f"invalid {side} context")
        row["entities"].append(_team_from_context(side, data))

        # Only the viewing player's hand is represented as hand_card entities.
        if side == "self":
            for slot, card in enumerate(data.get("hand", [])):
                entity, resources = _context_card(
                    card, side, "hand_card", f"self/hand_card/{slot}", slot=slot)
                row["entities"].append(entity)
                row["resources"].extend(resources)

        for slot, char in enumerate(data.get("characters", [])):
            char_ref = f"{side}/character/{slot}"
            char_entity, char_resources = _context_card(
                char, side, "character", char_ref, slot=slot)
            row["entities"].append(char_entity)
            row["resources"].extend(char_resources)
            attached = char.get("attachments", [])
            equipment_count = status_count = 0
            for index, attachment in enumerate(attached):
                shown = bool(attachment.get("shown", False))
                raw_id = attachment.get("card_id")
                attachment_id = None
                if shown and raw_id is not None:
                    value = _uint(raw_id, "card_id")
                    attachment_id = value or None
                kind = _attachment_kind(attachment_id)
                ref = f"{char_ref}/{kind}/{index}"
                entity, resources = _context_card(
                    attachment, side, kind, ref, slot=slot)
                row["entities"].append(entity)
                row["resources"].extend(resources)
                if kind == "equipment":
                    equipment_count += 1
                else:
                    status_count += 1
            char_entity["features"]["equipment_count"] = equipment_count
            char_entity["features"]["status_count"] = status_count

        for context_key, kind in (("summons", "summon"),
                                  ("supports", "support"),
                                  ("statuses", "status")):
            for slot, card in enumerate(data.get(context_key, [])):
                ref = f"{side}/{kind}/{slot}"
                entity, resources = _context_card(
                    card, side, kind, ref, slot=slot if kind != "status" else None)
                row["entities"].append(entity)
                row["resources"].extend(resources)

    refs = {entity["ref"] for entity in row["entities"]}
    if len(refs) != len(row["entities"]):
        raise ValueError("duplicate entity reference")
    for resource in row["resources"]:
        if resource["owner"] not in refs:
            raise ValueError(f"resource has unknown owner: {resource['owner']!r}")
        if not isinstance(resource["name"], str) or not resource["name"]:
            raise ValueError("resource has invalid name")
        _finite(resource["value"])

    for action in row["legal_actions"]:
        if not isinstance(action, dict) or "verb" not in action:
            raise ValueError("invalid legal action")
    row["_capture_meta"] = {
        "protocol_phase": protocol_phase,
        "round": record.get("round"),
        "own_turn": record.get("own_turn"),
        "opp_ended_round": opponent.get("ended_round"),
    }
    if card_ledger is not None:
        row["card_ledger"] = card_ledger
    return row


def visible_to_row(visible: dict[str, Any], *, legal_actions: list[dict[str, Any]] | None = None,
                   card_ledger: dict[str, Any] | None = None,
                   round_number: int | None = None,
                   own_turn: bool | None = None,
                   opp_ended_round: bool | None = None) -> dict[str, Any]:
    """Convert an older redacted ``visible-v1`` record to a V2 input row.

    This fallback cannot recover tokens lost by ``visible-v1``.  New capture
    code should call :func:`context_to_row` instead.
    """
    if visible.get("schema") != "visible-v1":
        raise ValueError("expected visible-v1")
    raw_phase = visible.get("phase")
    phase = _model_phase(raw_phase)
    state = dict(visible.get("state") or {})
    if round_number is not None:
        state["round"] = round_number
    if own_turn is not None:
        state["own_turn"] = int(own_turn)
    if opp_ended_round is not None:
        state["opp_ended_round"] = int(opp_ended_round)
    global_features = {}
    for key in ("round", "own_turn", "opp_ended_round"):
        if key in state:
            global_features[key] = _finite(state[key])
    entities: list[dict[str, Any]] = []
    for side in ("self", "opponent"):
        items = visible.get(side, [])
        team = [item for item in items if item.get("kind") == "team"]
        if len(team) != 1:
            raise ValueError(f"expected exactly one {side} team")
        entities.append(_team(side, team[0]))
        for item in items:
            kind = item.get("kind")
            if kind == "team":
                continue
            if kind == "character":
                index = int(item.get("features", {}).get("slot", 0))
                entities.append(_character(side, item, index))
            elif kind in ("summon", "support"):
                index = int(item.get("features", {}).get("slot", 0))
                entities.append(_entity(side, item, index))
            elif kind in ("status", "equipment"):
                owner = item.get("features", {}).get("owner_slot")
                if owner is None:
                    continue
                owner = int(owner)
                char_ref = f"{side}/character/{owner}"
                if not any(entity["ref"] == char_ref for entity in entities):
                    raise ValueError(f"unknown attachment owner: {owner}")
                index = len([
                    entity for entity in entities
                    if entity["ref"].startswith(char_ref + f"/{kind}/")
                ])
                entities.append(_attach(side, char_ref, item, kind, index, owner))
            elif kind == "hand_card":
                if side == "opponent":
                    raise ValueError("opponent hand identity is not visible")
                index = int(item.get("features", {}).get("slot", 0))
                entities.append(_entity(side, item, index))
            else:
                raise ValueError(f"unsupported visible entity: {kind!r}")
    actions = list(legal_actions or [])
    for action in actions:
        if not isinstance(action, dict) or "verb" not in action:
            raise ValueError("invalid legal action")
    row = {
        "phase": phase,
        "global": global_features,
        "entities": entities,
        "legal_actions": actions,
        "resources": [],
        "history": [],
        "public_history": None,
        "_capture_meta": {
            "protocol_phase": raw_phase,
            "round": state.get("round"),
            "own_turn": state.get("own_turn"),
            "opp_ended_round": state.get("opp_ended_round"),
        },
    }
    if card_ledger is not None:
        row["card_ledger"] = card_ledger
    return row


def board_state_to_row(
    state: dict[str, Any],
    *,
    legal_actions: list[dict[str, Any]] | None = None,
    context_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a published ``gcg-board-v1`` record to a V2 row.

    Supplying the paired ``gcg-context-v1`` record is preferred because it
    retains tokens and attached-card details.  Without it the already-redacted
    visible projection is used as a lossy fallback.
    """
    if state.get("schema") != "gcg-board-v1":
        raise ValueError("expected gcg-board-v1")
    if context_record is not None:
        return context_to_row(
            context_record,
            legal_actions=legal_actions,
            card_ledger=state.get("card_ledger"),
        )
    visible = state.get("visible")
    if not isinstance(visible, dict):
        raise ValueError("board has no visible projection")
    return visible_to_row(
        visible,
        legal_actions=legal_actions,
        card_ledger=state.get("card_ledger"),
    )


def board_to_row(
    board: Any,
    *,
    legal_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert a live ``Board`` after it has consumed at least one row."""
    raw = board.raw
    if not isinstance(raw, dict):
        raise ValueError("board has no snapshot")
    from .protocol_input import context
    return context_to_row(
        context(raw),
        legal_actions=legal_actions,
        card_ledger=board.card_ledger_snapshot(),
    )
