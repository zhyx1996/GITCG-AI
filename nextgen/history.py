"""Only public notifications delivered to this seat. Events are oldest first."""
from gitcg.proto import mutation_pb2 as m

LIMIT = 16
ENEMY = "敌"
PLAY = "打出"
KINDS = ("pad", "unavailable", "observed", "partial", "gap", PLAY,
         "技能", "出战", "结束", "unidentified_play")


def opponent_tokens(row):
    # Explicit None must override even a complete archived teacher prompt.
    log = row.get("public_history", row.get("provenance", {}).get("public_history"))
    if log is None:
        return [("unavailable", None)]
    partial = row.get("history_partial", False)
    events = []
    for _, side, verb, key in reversed(log[-LIMIT:]):
        if side != ENEMY:
            continue
        if verb == "gap":
            key = None
            partial = True
            if events and events[-1][0] == "gap":
                continue
        elif verb == PLAY and not key:
            verb, key, partial = "unidentified_play", None, True
        elif verb == "\u7ed3\u675f":
            key = None
        elif verb not in KINDS[5:9] or not key:
            verb, key, partial = "gap", None, True
        events.append((verb, key))
    return [("partial" if partial else "observed", None)] + events


def public_events(notification, seat):
    # Do not infer opponent events from their private RPC, hand, removals or dice.
    for change in notification.mutation:
        kind = change.WhichOneof("mutation")
        if kind not in {"skill_used", "switch_active", "remove_entity", "move_entity", "set_player_flag"}:
            continue
        event = getattr(change, kind)
        if kind == "move_entity":
            if event.from_where != m.ENTITY_AREA_HAND or event.reason not in (
                    m.MOVE_ENTITY_REASON_EQUIP, m.MOVE_ENTITY_REASON_CREATE_SUPPORT):
                continue
            who, verb, key = event.from_who, "打出", event.entity.definition_id
        elif kind == "remove_entity":
            if event.where != m.ENTITY_AREA_HAND or event.reason not in (
                    m.REMOVE_ENTITY_REASON_EVENT_CARD_PLAYED, m.REMOVE_ENTITY_REASON_EVENT_CARD_PLAY_NO_EFFECT):
                continue
            who, verb, key = event.who, "打出", event.entity.definition_id
        elif kind == "skill_used":
            if event.skill_type not in (m.SKILL_TYPE_NORMAL, m.SKILL_TYPE_ELEMENTAL,
                                        m.SKILL_TYPE_BURST, m.SKILL_TYPE_TECHNIQUE):
                continue
            who, verb, key = event.who, "技能", event.skill_definition_id
        elif kind == "switch_active":
            who, verb, key = event.who, "出战", event.character_definition_id
        else:
            if event.flag_name != m.PLAYER_FLAG_DECLARED_END or not event.flag_value:
                continue
            who, verb, key = event.who, "结束", None
        if key is None or key > 0:
            yield [notification.state.round_number, "我" if who == seat else "敌", verb, key]
