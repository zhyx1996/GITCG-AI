"""Training-only V3.1 boundary observations, collected separately from policy inputs."""
from baseline.baseline import player_view
from bridge import entities_for, ELEMENTS
from .horizons import public_board


def identities(state, seat):
    """Stable keys stay in the collector and never enter model inputs."""
    own, rival = state.player[seat], state.player[1-seat]
    return [[(x.id,x.definition_id) for x in zone]
            for zone in (own.support,own.summon,rival.summon)]


def progress_for(zones, final):
    values = []
    for zone in zones:
        for slot in range(4):
            if slot >= len(zone):
                values.extend([-1,-1])
            else:
                key = zone[slot]
                values.extend([int(key in final), final.get(key,-1)])
    return values


def snapshot(state, seat):
    obs = player_view(state, seat)
    own, rival = obs["player"][seat], obs["player"][1-seat]
    entities, _ = entities_for(own, rival)
    board = public_board(dict(entities=entities, provenance={"seat":seat}), seat)
    progress = {}
    for player, zone in ((own,"support"), (own,"summon"), (rival,"summon")):
        for obj in player.get(zone, []):
            progress[obj["id"],obj["definition_id"]] = (
                obj.get("variable_value",0)/8 if obj.get("variable_name") else -1)
    return board, progress, [own.get("dice",[]).count(i)/8 for i in range(1,9)]


def annotate(rows, boundaries):
    """Never infer a pre-settlement state from next-round observations."""
    following = {}
    for row in reversed(rows):
        seat = row["provenance"]["seat"]
        turn = row["global"]["round"]
        key = seat, turn
        if "pay31" in row:
            before = boundaries.get((seat, turn, "before"))
            after = boundaries.get((seat, turn, "after"))
            extra = {}
            if before:
                extra["end_board"] = before[0]
            if row.get("payment_version") == 32:
                row["settlement31"] = extra
                continue
            if after:
                extra["settlement"] = after[0]
                refs = boundaries.get(("refs",row["provenance"]["step"]))
                if refs is not None:
                    extra["progress"] = progress_for(refs,after[1])
            if key in following:
                other = following[key]
                team = next(e["features"] for e in other["entities"] if e["ref"]=="self")
                extra["resource"] = [team["dice_"+f]/8 for f in ELEMENTS] + [
                    other["global"][k] for k in ("can_skill","can_play","can_switch")]
            elif before:
                extra["resource"] = before[2]+[0,0,0]
            row["settlement31"] = extra
        following[key] = row
