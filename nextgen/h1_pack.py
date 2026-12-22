"""Pack H1 rows in disjoint blocks of ten games."""
import random, time, zlib, json
from .h1_data import ROOT, SEED
from .features import batch
from .catalog import Catalog
from .preview import SLOTS
import torch


def pack(i, catalog, root=ROOT):
    path = root/f"block-{i}.pt"
    if path.exists():
        return
    rows = []
    for j in range(i*10,i*10+10):
        while not (root/f"{j}.json").exists():
            time.sleep(2)
        rows.extend(json.loads(zlib.decompress((root/f"{j}.z").read_bytes())))
    random.Random(SEED+i).shuffle(rows)
    groups = []
    for start in range(0,len(rows),64):
        chunk = rows[start:start+64]
        x = batch(chunk,catalog,indexed=True)
        slots, idx, y = [], [], []
        for b,r in enumerate(chunk):
            refs = {e["ref"]:k for k,e in enumerate(r["entities"],1)}
            slots.append([refs[key] for key in SLOTS])
            assert len(r["preview_v1"]) == int(x["act_keep"][b].sum())
            for j,t in enumerate(r["preview_v1"]):
                if t is not None:
                    idx.append((b,j))
                    y.append(t)
        groups.append((x,torch.tensor(slots),torch.tensor(idx),torch.tensor(y,dtype=torch.float)))
    tmp = path.with_suffix(".tmp")
    torch.save(groups,tmp)
    tmp.replace(path)


if __name__=="__main__":
    torch.set_num_threads(1)
    catalog = Catalog()
    for i in range(100):
        pack(i,catalog)
        print(i+1,flush=True)
