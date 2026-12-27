"""Paired cache-only transfer test against expert on decks absent from Multi-01."""
import argparse
import json
import random
import zlib
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch

from . import v2_online as v
from .ppo_suite import EXPERTS, DECKS
from .catalog import Catalog, TEXT, RULES, CACHE73
from .multi_audit import compare
from .ledger import skill_effects
from agents import inference
from agents.adapters import SELECTABLE_DECKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pairs", type=int, default=300)
    args = p.parse_args()
    if RULES != "v7.3.0" or args.pairs < 1:
        p.error("requires GITCG_RULES=v7.3.0 and positive pairs")
    root = args.root
    games = Path("runs/v2-multi-01")
    cp = games/"last.pt"
    seen = set()
    files = sorted(games.glob("batch-*/*.json.z"))
    if len(files) != 16384:
        raise ValueError("incomplete Multi-01")
    print("Checking training deck IDs",flush=True)
    for f in files:
        prefix = zlib.decompressobj().decompress(f.read_bytes(),4096)
        if b',"actions":' not in prefix:
            prefix = zlib.decompress(f.read_bytes())
        seen.update(json.loads(prefix.split(b',"actions":',1)[0]+b"}")["decks"])
    skill_effects(True)
    arena = v.DeckPool()
    roster = json.loads((games/"environment.json").read_bytes())["roster"]
    excluded = {tuple(sorted(d["characters"])) for d in roster + [SELECTABLE_DECKS["kaveh"]]}
    eligible = {t:[d for d in ds if d["id"] not in seen] for t,ds in arena.teams.items() if t not in excluded}
    rng = random.Random(198432100)
    decks = []
    while len(decks)<args.pairs:
        teams = sorted(t for t in eligible if eligible[t])
        if not teams:
            raise ValueError(f"only {len(decks)} eligible decks")
        for t in rng.sample(teams,min(len(teams),args.pairs-len(decks))):
            decks.append(eligible[t].pop(rng.randrange(len(eligible[t]))))
    print("Selected",len(decks),"decks",len({tuple(sorted(d["characters"])) for d in decks}),"teams",flush=True)
    v.write_json(root/"selected.json",decks)
    jobs = [(198432100+i,"expert",s,d,dict(DECKS[EXPERTS[i%6]]),str(cp))
            for i,d in enumerate(decks) for s in (0,1)]
    original = v.torch.load(CACHE73, map_location="cpu", weights_only=True)
    results = {}
    for arm in ("frozen","last2","full"):
        path = CACHE73 if arm=="frozen" else root/arm/"pilot.pt"
        data = v.torch.load(path,map_location="cpu",weights_only=True)
        cat = Catalog()
        if data["ids"] != original["ids"] or not v.torch.isfinite(data["vectors"]).all():
            raise ValueError("invalid cache")
        cat.features[1:,:TEXT].copy_(data["vectors"])
        folder = root/arm/"matches"
        folder.mkdir(exist_ok=True)
        signature = sha256(cp.read_bytes()+path.read_bytes()+json.dumps(jobs,sort_keys=True).encode()).hexdigest()
        manifest = folder/"manifest.txt"
        if manifest.exists() and manifest.read_text()!=signature:
            raise ValueError("evaluation changed")
        manifest.write_text(signature)
        scores = {}
        print(arm,len(jobs),flush=True)
        # Only the parent GPU server resolves features. Workers send indices.
        with patch.object(inference,"Catalog",lambda:cat), v.rollout_pool(4,v.worker_device,limit=8,wait_ms=1) as pool:
            todo = {}
            for job in jobs:
                seed,_,seat = job[:3]
                f = folder/f"{seed}-{seat}.json"
                if f.exists():
                    scores[seed,seat] = int(json.loads(f.read_bytes())["won"])
                else:
                    todo[pool.submit(v.eval_play,job)] = (job,f)
            for future in v.as_completed(todo):
                job,f = todo[future]
                row = future.result()
                if row.get("engine_error"):
                    row = pool.submit(v.eval_play,job).result()
                if row.get("engine_error"):
                    raise RuntimeError(row)
                v.write_json(f,row)
                scores[job[0],job[2]] = int(row["won"])
                if len(scores)%50==0:
                    print(arm,len(scores),flush=True)
        if arm=="frozen":
            baseline = scores
        results[arm] = compare(baseline,scores)
        v.write_json(root/"paired.json",results)
        print(results[arm],flush=True)


if __name__=="__main__":
    main()
