"""Snapshot and validate public deck codes from the Miyoushe card plaza."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import tarfile

import requests

if __name__ == "__main__":
    os.environ.setdefault("GITCG_RULES", "v7.3.0")

from bridge import require
from gitcg import CreateParam, Deck, State, low_level
from nextgen.catalog import Catalog, RULES
from arena.import_decks import ASSET_HASH, decode, validate


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs" / "plaza-recent"
ASSETS = ROOT / ".assets" / "research"
SUMMIT_DATA = ROOT / "data" / "arena" / "decks.jsonl"
SOURCE = DATA / "miyoushe-source.json"
OUT = DATA / "miyoushe-decks.jsonl"
REPORT = DATA / "miyoushe-import.json"
META73 = DATA / "assets-manager-0.23.0.tgz"
HASH73 = "5407ceb2c1088297452a04e90bf444083b55ce9491039b5f2e0021b7b77cda34"
API = "https://api-takumi.mihoyo.com/event/cardsquare/"
PAGE = "https://webstatic.mihoyo.com/ys/event/bbs-lineup-qskp/index.html"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": PAGE,
}


def _public_record(row):
    """Keep identifiers, the deck code, and declared roster; omit user content."""
    return {
        "id": row["id"],
        "card_code": row.get("card_code"),
        "role_ids": [entry["basic"]["item_id"] for entry in row["role_cards"]],
        "published_at": row.get("created_at"),
    }


def fetch():
    if RULES == "v7.3.0" and not META73.exists():
        res = requests.get("https://registry.npmjs.org/@gi-tcg/assets-manager/-/assets-manager-0.23.0.tgz",
                           timeout=60)
        res.raise_for_status()
        require(sha256(res.content).hexdigest() == HASH73, "unexpected 7.3 assets archive")
        DATA.mkdir(parents=True, exist_ok=True)
        META73.write_bytes(res.content)
    session = requests.Session()
    session.trust_env = False
    session.headers.update(HEADERS)
    rows = {}
    now = datetime.now(timezone.utc)
    cutoff = now.timestamp() - 90 * 86400
    for label in (14, 19, 20):
        token = ''
        for page in range(5):
            res = session.post(API+'index', json=dict(label_id=label,page_token=token),timeout=15)
            res.raise_for_status()
            data = res.json()['data']
            before = len(rows)
            for row in data['list']:
                if label not in row['label_ids'] or int(row['created_at']) < cutoff:
                    continue
                rows[row['id']] = dict(_public_record(row), labels=row['label_ids'],
                    names=[r['basic']['name'] for r in row['role_cards']],
                    likes=row['like_cnt'], favourites=row['favour_cnt'])
            token = data.get('next_page_token')
            if not token or (len(rows)==before and page>0):
                break
            time.sleep(.3)
    require(rows, 'empty feed')
    SOURCE.parent.mkdir(exist_ok=True, parents=True)
    SOURCE.write_text(json.dumps(dict(schema=1,api=API+'index',retrieved_at=now.isoformat(),records=list(rows.values())),ensure_ascii=False),encoding='utf8')

def rebuild():
    require(SOURCE.is_file(), "missing Miyoushe source snapshot; run with --refresh")
    snapshot = json.loads(SOURCE.read_text(encoding="utf8"))
    require(snapshot.get("schema") == 1, "unexpected snapshot schema")
    require(SUMMIT_DATA.is_file(), "missing existing deck pool")
    archive_path, expected = (META73, HASH73) if RULES == "v7.3.0" else (
        ASSETS / "registry.npmmirror.com.tgz", ASSET_HASH)
    require(archive_path.is_file(), "missing engine deck metadata; run with --refresh")
    require(sha256(archive_path.read_bytes()).hexdigest() == expected, "unexpected assets archive")
    with tarfile.open(archive_path) as archive:
        rules = json.load(archive.extractfile("package/dist/data/deck.json"))
        lookup = json.load(archive.extractfile("package/dist/data/share_id.json"))
    require(rules["allVersions"][-1] == RULES, "deck metadata version mismatch")
    known = Catalog().index

    summit_ids, names = set(), {}
    for line in SUMMIT_DATA.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        summit_ids.add(row["id"])
        names.update(zip(row["characters"], row["names"]))

    records, rejected = {}, []
    counts = Counter(source_records=len(snapshot["records"]))
    for source in snapshot["records"]:
        code = source.get("card_code")
        try:
            require(bool(code), "missing_code")
            ids = decode(code, lookup)
            validate(ids, list(map(int, source["role_ids"])), rules, known)
            state = State(create_param=CreateParam(Deck(ids[:3], ids[3:]), Deck(ids[:3], ids[3:]),
                                                   version=RULES))
            require(state.round_number() in (0, 1), "unexpected_initial_state")
        except Exception as exc:
            rejected.append({"id": source["id"], "reason": str(exc)[:120]})
            continue

        names.update(zip(ids[:3],source["names"]))
        chars, actions = ids[:3], ids[3:]
        key = (tuple(chars), tuple(sorted(actions)))
        row = records.setdefault(key, dict(ids=ids, refs=[]))
        row["refs"].append("miyoushe/" + source["id"])
        counts["accepted_records"] += 1

    pool = []
    for (chars, actions), meta in sorted(records.items()):
        ids = meta["ids"]
        key = sha256(json.dumps([list(chars), list(actions)]).encode()).hexdigest()[:16]
        require(all(char in names for char in chars), "missing character name")
        pool.append({
            "id": key,
            "characters": list(chars),
            "cards": list(actions),
            "names": [names[char] for char in chars],
            "source": "miyoushe", "latest": None,
            "refs": sorted(meta["refs"]),
        })

    require(pool, "empty Miyoushe deck pool")
    require(len({row["id"] for row in pool}) == len(pool), "duplicate Miyoushe deck id")
    counts.update(
        unique_decks=len(pool),
        summit_overlap=sum(row["id"] in summit_ids for row in pool),
        new_vs_summit=sum(row["id"] not in summit_ids for row in pool),
        rejected=len(rejected),
    )
    require(counts["accepted_records"] + counts["rejected"] == counts["source_records"],
            "lost Miyoushe source records")
    require(counts["summit_overlap"] + counts["new_vs_summit"] == counts["unique_decks"],
            "bad overlap accounting")

    OUT.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                           for row in pool), encoding="utf8")
    report = {
        "source": SOURCE.name,
        "api": snapshot["api"],
        "retrieved_at": snapshot["retrieved_at"],
        "gitcg": low_level.version(),
        "rules": RULES,
        "counts": counts,
        "rejected": rejected,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--refresh"]:
        fetch()
    elif sys.argv[1:]:
        raise SystemExit("usage: python -m arena.import_miyoushe [--refresh]")
    rebuild()

