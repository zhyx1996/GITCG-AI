"""Public Piovium 7.3 metadata. Definition costs are never a live price."""
from functools import lru_cache
import json
from pathlib import Path


def _cost(parts):
    cost = [0] * 12
    for kind, count in parts:
        if not 0 <= kind < 12 or count < 0:
            raise ValueError("invalid definition cost")
        cost[kind] += count
    return cost


@lru_cache(maxsize=1)
def definitions():
    home = Path(__file__).parent
    data = json.loads((home / "piovium/capture-definitions.json").read_bytes())
    if data["version"] != "v7.3.0":
        raise ValueError("capture definition version mismatch")
    for key in ("barrierWhilePresent", "usageVisible"):
        data[key] = frozenset(data[key])
    data["characters"] = json.loads((home.parent / "nextgen/character_skills.json").read_bytes())[data["version"]]
    return data


def add_definitions(row):
    """Mirror exposeEntity/exposeCharacter using only known visible entities."""
    data = definitions()
    details = row.setdefault("card_details", {})
    costs = []
    active = {}
    tags = {}
    skills = []
    for obj in row["entities"]:
        key = str(obj.get("card_id"))
        ref, f = obj["ref"], obj["features"]
        if obj["kind"] == "character":
            if f.get("active"):
                active[obj["side"]] = ref
                if obj["side"] == "self":
                    skills = data["characters"].get(key, [])
            if special := data["special"].get(key):
                for resource in row["resources"]:
                    if resource["owner"] == ref and resource["name"] == special["variableName"]:
                        # The character's visible gauge and its actual resource
                        # cap are different concepts (e.g. Fighting Spirit).
                        f.update(energy=resource["value"], max_energy=special["slotSize"])
            continue
        parts = data["costs"].get(key)
        definition = _cost(parts) if parts is not None else None
        if definition is not None:
            f["cost"] = sum(definition[:9])
        if obj["kind"] == "hand_card" and obj["side"] == "self":
            costs.append([ref, definition])
        if (obj.get("card_id") in data["usageVisible"] and "uses" in f
                and obj["kind"] != "hand_card"
                and not any(r["owner"] == ref and r["name"] == "usage" for r in row["resources"])):
            row["resources"].append(dict(owner=ref, name="usage", value=f["uses"]))
        bits = data["cardTags"].get(key, 0)
        for mod in details.get(ref, {}).get("mods", ()):
            bits |= data["attachmentTags"].get(str(mod["id"]), 0)
        if bits:
            details.setdefault(ref, {})["tags"] = bits
        if key in data["equipment"]:
            details.setdefault(ref, {})["equipment"] = data["equipment"][key]

    # Iterate separately so the visible entity order is immaterial.
    for obj in row["entities"]:
        if obj["kind"] not in ("status", "equipment", "summon"):
            continue
        key, ref, side = str(obj.get("card_id")), obj["ref"], obj["side"]
        if ref.startswith(side + "/character/"):
            owner = ref.rsplit("/", 2)[0]
            if side == "self" and owner == active.get(side):
                for skill, *parts in data["techniques"].get(key, ()):
                    costs.append([skill, _cost(parts)])
        else:
            owner = active.get(side)
        bits = data["characterTags"].get(key, 0)
        # Some barriers disappear when spent without displaying a counter.
        # Equipment with a hidden, rechargeable barrier has no such guarantee.
        if not obj["features"].get("uses", obj.get("card_id") in data["barrierWhilePresent"]):
            bits &= ~2
        if owner and bits:
            tags[owner] = tags.get(owner, 0) | bits
    for ref, bits in tags.items():
        details.setdefault(ref, {})["tags"] = bits
    costs.extend([skill, _cost(parts)] for skill, *parts in skills)
    row["state_costs"] = costs
