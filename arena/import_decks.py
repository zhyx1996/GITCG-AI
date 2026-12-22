"""Rebuild the local deck pool from two pinned, read-only public archives."""
from base64 import b64decode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from gitcg import CreateParam, Deck, State, low_level

from bridge import require
from nextgen.catalog import Catalog, RULES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "arena"
SOURCE = ROOT / ".assets" / "research"
SUMMIT = "37987cd6bf7bb1a3aaef65f1083e5a35f6a261d3"
ASSET_HASH = "ea8438fe27513259de733078ff6f5abeb5c6385e16c8e67628caf564a72d79ed"
SINGLE = {"GCG_TAG_LEGEND", "GCG_TAG_CARD_BLESSING"}


def decode(code, lookup):
    data = b64decode(code, altchars=b"-_", validate=True)
    require(len(data) == 51, "malformed deck code")
    payload = bytes((v-data[-1]) % 256 for v in data[:50:2]+data[1:50:2])
    bits = int.from_bytes(payload, "big")
    return [lookup[str((bits >> (400 - 12*(i+1))) & 4095)] for i in range(33)]


def validate(ids, declared, rules, known):
    chars, cards = ids[:3], ids[3:]
    require(chars == declared, "roster_mismatch" if sorted(chars) != sorted(declared) else "order_mismatch")
    require(len(set(chars)) == 3 and len(cards) == 30, "bad_size")
    require(all(k in known for k in ids), "missing_semantics")
    tags = Counter(tag for k in chars for tag in rules["characters"][str(k)]["tags"])
    for key, count in Counter(cards).items():
        info = rules["actionCards"][str(key)]
        require(count <= (1 if SINGLE.intersection(info["tags"]) else 2), "copy_limit")
        char, tag = info["relatedCharacterId"], info["relatedCharacterTag"]
        require(char is None or char in chars, "talent")
        require(tag is None or tags[tag] >= 2, "resonance")


def version_key(version):
    return tuple(map(int, version.split(".")))


def rebuild():
    OUT.mkdir(parents=True, exist_ok=True)
    require(low_level.version() == "0.23.0", "engine mismatch")
    am_path = SOURCE / "registry.npmmirror.com.tgz"
    require(sha256(am_path.read_bytes()).hexdigest() == ASSET_HASH, "unexpected assets archive")
    with tarfile.open(am_path) as am:
        rules = json.load(am.extractfile("package/dist/data/deck.json"))
        lookup = json.load(am.extractfile("package/dist/data/share_id.json"))
    require(rules["allVersions"][-1] == RULES, "deck metadata version mismatch")
    known = Catalog().index
    rejected, records = [], {}
    counts = Counter()
    with tarfile.open(SOURCE / "summit.tar.gz") as archive:
        members = {m.name.split("/", 1)[1]: m for m in archive if m.isfile()}
        require(all(m.name.startswith(f"gjfLeo-summoners-summit-{SUMMIT[:7]}/") for m in members.values()),
                "unexpected summit revision")
        (OUT/"summit-LICENSE.txt").write_bytes(archive.extractfile(members["LICENSE"]).read())
        cards = {}
        for name in ("character", "action"):
            cards.update(json.load(archive.extractfile(members[f"server/data/misc/{name}-cards.json"])))
        for card in cards.values():
            require(lookup[str(card["shareId"])] == int(card["id"]), "share maps differ")
        for path, member in sorted(members.items()):
            if not path.startswith("server/data/games/") or not path.endswith(".json"):
                continue
            game = json.load(archive.extractfile(member))
            counts["game_records"] += 1
            found = False
            for side in "AB":
                record = game[f"player{side}Deck"]
                code = record.get("deckCode")
                if not code:
                    continue
                found = True
                counts["deck_records"] += 1
                try:
                    ids = decode(code, lookup)
                    validate(ids, list(map(int, record["characters"])), rules, known)
                except (ValueError, KeyError) as exc:
                    rejected.append([game["id"], side, str(exc)])
                    continue
                # Character position matters. Shuffle the action multiset independently at play time.
                key = (tuple(ids[:3]), tuple(sorted(ids[3:])))
                row = records.setdefault(key, dict(versions=Counter(), refs=[]))
                row["versions"][game["gameVersion"]] += 1
                row["refs"].append(game["id"] + "/" + side)
            counts["games_with_code"] += int(found)
    pool = []
    for (chars, actions), meta in sorted(records.items()):
        deck = Deck(list(chars), list(actions))
        try:
            state = State(create_param=CreateParam(deck, deck, version=RULES))
            require(state.round_number() in (0, 1), "unexpected initial state")
        except Exception as exc:
            rejected.extend([*ref.split("/"), "engine:"+str(exc)[:120]] for ref in meta["refs"])
            continue
        key = sha256(json.dumps([chars, actions]).encode()).hexdigest()[:16]
        pool.append(dict(id=key, characters=chars, cards=actions,
                         names=[cards[str(i)]["name"]["zh"] for i in chars],
                         latest=max(meta["versions"], key=version_key), **meta))
    require(pool and len({d["id"] for d in pool}) == len(pool), "empty or duplicate key")
    pool.sort(key=lambda d: (version_key(d["latest"]), len(d["refs"])), reverse=True)
    counts.update(unique_decks=len(pool), accepted_records=sum(len(p["refs"]) for p in pool),
                  ordered_rosters=len({d["characters"] for d in pool}),
                  unordered_rosters=len({tuple(sorted(d["characters"])) for d in pool}),
                  held_332004=sum(332004 in d["cards"] for d in pool))
    require(counts["accepted_records"] + len(rejected) == counts["deck_records"], "lost source records")
    report = dict(commit=SUMMIT, gitcg=low_level.version(), rules=RULES, counts=counts,
                  rejected=Counter(x[2] for x in rejected), by_latest=Counter(d["latest"] for d in pool))
    (OUT/"decks.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False, separators=(",", ":"))+"\n"
                                            for d in pool), encoding="utf8")
    for filename, result in (("import", report), ("rejected", rejected)):
        (OUT/f"{filename}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    rebuild()
