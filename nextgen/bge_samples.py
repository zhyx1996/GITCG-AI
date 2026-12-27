"""Bounded, deterministic sampling for the frozen and tuned text probes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
import zlib

SLOTS = [f"{s}/character/{i}" for s in ("self","opponent") for i in range(3)]


def partition(seed):
    bucket=int(sha256(str(seed).encode()).hexdigest(),16)%10
    return "test" if bucket==0 else "valid" if bucket==1 else "train"


def sources(root, limit, extra, cards, definitions):
    expected = dict(rules="v7.3.0",cards=cards,definitions=definitions)
    groups = []
    for folder in (root,*extra):
        env=json.loads((folder/"environment.json").read_bytes())
        if any(env.get(k)!=v for k,v in expected.items()):
            raise ValueError(f"incompatible source {folder.name}")
        files=sorted(folder.glob("batch-*/*.json.z"))
        if not groups:
            if len(files)<limit:
                raise ValueError(f"waiting for primary games: {len(files)}/{limit}")
            files=files[:limit]
        if groups or limit==16384:
            summary=json.loads((folder/"summary.json").read_bytes())
            if summary["metrics"][-1]["games"]!=len(files):
                raise ValueError(f"incomplete source {folder.name}")
        groups.append((folder.name, files))
    return groups


def sample(groups, card_parts):
    banks={k:defaultdict(list) for k in ("train","valid","test")}
    seen=set()
    counts=Counter()
    rng=random.Random(73)
    report=[]
    for source,(name,files) in enumerate(groups):
        digest=sha256()
        stats=Counter()
        # Supplement only training definitions underrepresented in the main run.
        eligible={k for k,p in card_parts.items() if p=="train" and counts[k]<128}
        for file in files:
            raw=file.read_bytes()
            digest.update(sha256(raw).digest())
            game=json.loads(zlib.decompress(raw))
            seed=game["seed"]
            key=(seed,game["seat"],tuple(game["decks"]))
            if key in seen:
                stats["duplicate"]+=1
                continue
            seen.add(key)
            part=partition(seed)
            if source and part!="train":
                continue
            stats[part]+=1
            for row in game["actions"]:
                if "preview_v1" not in row:
                    continue
                chars={e["ref"]:e["features"] for e in row["entities"] if e["kind"]=="character"}
                if not all(k in chars for k in SLOTS):
                    continue
                for a,y in zip(row["legal_actions"],row["preview_v1"],strict=True):
                    if y is None or not a.get("action_id"):
                        continue
                    cid=int(a["action_id"].split("/")[-1])
                    if card_parts.get(cid)!=part or (source and cid not in eligible):
                        continue
                    counts[cid]+=1
                    stats["matched"]+=1
                    pool=banks[part][cid]
                    pos=len(pool) if len(pool)<128 else rng.randrange(counts[cid])
                    if pos>=128:
                        continue
                    ctx=[v for k in SLOTS for v in (chars[k]["hp"]/10,chars[k]["active"],
                         chars[k]["aura_count"],float(a.get("target")==k))]
                    item=(ctx,[sum(t[j] for t in y) for j in (0,1,3,5)])
                    if pos==len(pool):
                        pool.append(item)
                    else:
                        pool[pos]=item
        report.append(dict(name=name,files=len(files),sha256=digest.hexdigest(),**stats))
    return banks,dict(sources=report,available=dict(counts),
                      coverage={k:len(v) for k,v in banks.items()})


def select_pairs(bank, ids, ix, training, rng):
    for j,i in enumerate(ix):
        pool=bank.get(ids[i])
        if not pool:
            continue
        if training:
            # One draw per definition. Half the draws favour healing, KO or reaction.
            rare=[x for x in pool if any(x[1][1:])]
            yield j,rng.choice(rare if rare and rng.random()<.5 else pool)
        else:
            for example in pool:
                yield j,example
