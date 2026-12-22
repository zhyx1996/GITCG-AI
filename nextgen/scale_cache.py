"""Pack visible decision features once, shared across the ablation runs."""
from collections import Counter
import json
import random
import time
import zlib
import torch
from .scale_data import DATA, ROOT
from .features import batch
from .catalog import Catalog
from .ppo_suite import require, write_json

CACHE = ROOT/"cache"
INIT = 8150


def pack(i, catalog):
    file = CACHE/f"{i}.pt"
    meta = CACHE/f"{i}.json"
    if meta.exists() and file.exists():
        return json.loads(meta.read_text())
    markers = [DATA/f"{n}.json" for n in range(i*10,i*10+10)]
    while not all(p.exists() for p in markers):
        time.sleep(3)
    rows = []
    for p in markers:
        left,right = json.loads(p.read_text())
        require(left["agents"] == ["expert","dstcg"] and right["agents"] == ["dstcg","expert"]
                and left["decks"] == right["decks"][::-1], "invalid pairing")
        for g in (left,right):
            samples = json.loads(zlib.decompress((DATA/g["file"]).read_bytes()))
            require(len(samples)==g["rows"],"row count")
            for row in samples:
                require(row["teacher_agent"] in ("expert","dstcg") and
                        len(row["legal_actions"])>1 and "fallback" not in row["teacher_method"],
                        "bad teacher")
                for entity in row["entities"]:
                    if entity["side"]=="opponent":
                        require(entity["kind"]!="hand_card" and all(
                            not k.startswith("dice_") or k=="dice_count"
                            for k in entity["features"]), "private feature")
            rows.extend(samples)
    random.Random(INIT+i).shuffle(rows)
    groups = []
    for start in range(0,len(rows),64):
        chunk = rows[start:start+64]
        x = batch(chunk,catalog,indexed=True)
        y = [{k:r[k] for k in ("chosen","outcome","teacher_agent","next_public_count") if k in r}
             for r in chunk]
        for label,r in zip(y,chunk):
            label["size"] = len(r["legal_actions"])
        groups.append((x,y))
    tmp = file.with_suffix(".tmp")
    torch.save(groups,tmp)
    tmp.replace(file)
    info = dict(rows=len(rows),counts=dict(Counter(r["teacher_agent"] for r in rows)),
                aux=sum("next_public_count" in r for r in rows),size=file.stat().st_size)
    write_json(meta,info)
    return info


if __name__=="__main__":
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True)
    catalog = Catalog()
    for i in range(250):
        info = pack(i,catalog)
        print(i,info,flush=True)
