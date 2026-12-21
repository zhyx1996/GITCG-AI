"""Value-only observations from the verified GITCG-Bench in-loop archive."""
import hashlib
import json
import random
import tarfile
import zstandard
from bridge import entities_for, require

SHA = "00ef76505449a39c9bd15f3da35861091dd8a2cdaf9b1e4d1708b4adb7ca2ea2"


def public_rows(game):
    store = game["store"]

    def get(value):
        return store[value["$"]] if isinstance(value, dict) and "$" in value else value

    def player(raw):
        chars = []
        for ref in get(raw["characters"]):
            obj = get(ref)
            values = get(obj["variables"])
            chars.append(dict(id=obj["id"], definition_id=get(obj["definition"])["id"],
                              health=values["health"], max_health=values["maxHealth"],
                              defeated=not values["alive"], energy=values["energy"],
                              max_energy=values["maxEnergy"], aura=values["aura"]))
        return dict(character=chars, active_character_id=raw["activeCharacterId"],
                    hand_count=len(get(raw["hands"])), dice_count=len(get(raw["dice"])),
                    pile_count=len(get(raw["pile"])))

    end = get(game["log"][-1]["s"])
    if end["phase"] != "gameEnd" or end["winner"] not in (0,1):
        return []
    rows = []
    for item in game["log"]:
        state = get(item["s"])
        if not item.get("r") or state["phase"] != "action" or state["winner"] is not None:
            continue
        seat = state["currentTurn"]
        players = get(state["players"])
        own, enemy = get(players[seat]), get(players[1-seat])
        me, other = player(own), player(enemy)
        entities, _ = entities_for(me, other)
        for entity in entities:
            features = entity["features"]
            if entity["kind"] == "team":
                src = me if entity["side"] == "self" else other
                entity["features"] = {key:src[key] for key in ("dice_count","hand_count")}
                entity["features"]["deck_count"] = src["pile_count"]
            else:
                features.pop("status_count")
                features.pop("equipment_count")
        rows.append({"phase":"action", "global":dict(round=state["roundNumber"],own_turn=1,
                    opp_ended_round=int(enemy["declaredEnd"])), "entities":entities,
                    "legal_actions":[], "resources":[], "history":[],
                    "outcome":float(end["winner"]==seat)})
    return rows


def load(path, limit=256):
    selected, seen = [], set()
    rng = random.Random(19)
    if path.is_dir():
        hashes = {line.split()[1].split('/')[-1]:line.split()[0] for line in
                  (path.parent/'SHA256SUMS.txt').read_text().splitlines() if line.strip()}
        paths = sorted(path.glob('*.tar.zst'), key=lambda p: ('battles' not in p.name,'measure' not in p.name,p.name))
    else:
        paths, hashes = [path], {path.name: SHA}
    for path in paths:
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream,'sha256').hexdigest()==hashes[path.name],'bad archive')
        with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as reader:
            with tarfile.open(fileobj=reader,mode="r|") as archive:
                for entry in archive:
                    if not entry.isfile() or not entry.name.endswith("/game_state_log.json"):
                        continue
                    game = json.load(archive.extractfile(entry))
                    if game["gv"] != "v4.0.0":
                        continue
                    rows = public_rows(game)
                    if not rows:
                        continue
                    digest = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    selected.append(rng.sample(rows,min(12,len(rows))))
                    if len(selected) == limit:
                        break
        print(path.name,len(selected),flush=True)
        if len(selected)==limit:
            break
    print("unique games",len(selected),flush=True)
    require(len(selected)==limit,"too few games")
    return selected
