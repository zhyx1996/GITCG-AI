"""Paired Swiss tournament with a frozen policy, resumable by match."""
import os
os.environ["GITCG_RULES"]="v7.3.0"
import json, random, math
from pathlib import Path
from collections import defaultdict, Counter
from hashlib import sha256
from concurrent.futures import as_completed
from arena.pool import DATA
from .ppo_suite import seats, write_json, retryable_engine_error
from arena.match import match
from tempfile import TemporaryDirectory
import zlib
from .rollout_pool import rollout_pool
from .adapt_cache import AdaptCache
from agents.adapters import SELECTABLE_DECKS

ROOT=Path("runs/v33-ppo-04")
OUT=Path("runs/v33-screen-04")
CP=Path("runs/v33-ppo-03/last.pt")
ROUNDS=6

def pairings(ids, points, history, n):
    rng=random.Random(816430+n)
    for _ in range(100):
        order=sorted(ids,key=lambda i:(points[i],rng.random()))
        pairs=[]
        while order:
            a=order.pop()
            j=next((j for j in range(len(order)-1,-1,-1) if order[j] not in history[a]),None)
            if j is None:
                break
            pairs.append((a,order.pop(j)))
        if len(pairs)*2==len(ids):
            return pairs
    raise RuntimeError("incomplete pairings")

def play(job):
    seed,opp,seat,a,b,cp=job
    names,decks=seats(seed,opp,seat,a,b)
    for attempt in range(3):
        prep=[]
        try:
            with TemporaryDirectory() as tmp:
                row,actions=match(names,decks,seed,Path(tmp)/"match",headless=True,
                                  no_shuffle=True,duel_weights=[cp,cp],preparation_out=prep)
            break
        except RuntimeError as exc:
            if attempt==2 or not retryable_engine_error(exc):
                raise
    row.update(seat=seat,checkpoint=cp)
    for r in actions:
        who=r["provenance"]["seat"]
        r["outcome"]=.5 if row["winner"] is None else float(row["winner"]==who)
    sample=dict(report=row,actions=actions,preparation=prep)
    file=OUT/f"{seed}-{seat}.json.z"
    tmp=file.with_suffix(".pending")
    tmp.write_bytes(zlib.compress(json.dumps(sample,separators=(",",":")).encode(),2))
    tmp.replace(file)
    return row

def rank(decks,protected,points,history):
    def key(i):
        return (points[i],sum(points[j] for j in history[i]),i)
    removed=[]
    for low,high,rate in [((0,0),(6,0),.70),((6,0),(7,1),.50)]:
        group=[i for i,d in decks.items() if low<=tuple(map(int,d["latest"].split(".")))<high]
        eligible=sorted(set(group)-protected,key=key)
        count=math.floor(len(group)*rate+.5)
        if len(eligible)<count:
            raise ValueError("protected quota")
        removed.extend(eligible[:count])
    return removed

def main():
    import torch
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    env=json.loads((ROOT/"environment.json").read_bytes())
    decks={d["id"]:d for d in map(json.loads,DATA.read_bytes().splitlines())}
    safe=list(SELECTABLE_DECKS.values())+env["roster"]+[d for d,c in env["training_decks"]]+json.loads((DATA.parent/"creators/bilibili-30888506.json").read_bytes())["decks"]
    def signature(d):
        return tuple(sorted(d["characters"])),tuple(sorted(d["cards"]))
    keep={signature(d) for d in safe}
    protected={i for i,d in decks.items() if signature(d) in keep}
    adapt=AdaptCache("runs/bge-formal01/full/pilot.pt",ROOT,CP)
    if len(decks)!=4332 or sha256(CP.read_bytes()).hexdigest()!=env["start"] or adapt.sha!=env["cards"]:
        raise ValueError("unexpected inputs")
    stamp=dict(cards=adapt.sha,model=env["start"],pool=sha256(DATA.read_bytes()).hexdigest(),protected=sorted(protected),rounds=ROUNDS)
    path=OUT/"manifest.json"
    if path.exists() and json.loads(path.read_bytes())!=stamp:
        raise ValueError("changed inputs")
    write_json(path,stamp)
    points=Counter()
    history=defaultdict(set)
    with rollout_pool(4,None,limit=4,wait_ms=1,adapt=adapt) as pool:
        for n in range(ROUNDS):
            pending={}
            jobs={}
            for k,(a,b) in enumerate(pairings(sorted(decks),points,history,n)):
                history[a].add(b)
                history[b].add(a)
                seed=865000000+n*10000+k
                for seat in (0,1):
                    job=(seed,"transformer",seat,decks[a],decks[b],str(CP))
                    file=OUT/f"{seed}-{seat}.json"
                    jobs[file]=job
                    if not file.exists() or not file.with_suffix(".json.z").exists():
                        pending[pool.submit(play,job)]=file
            print("round",n+1,"pending",len(pending),flush=True)
            for count,future in enumerate(as_completed(pending),1):
                write_json(pending[future],future.result())
                if count%100==0:
                    print("completed",n+1,count,flush=True)
            for file,(seed,_,seat,a,b,cp) in jobs.items():
                r=json.loads(file.read_bytes())
                if (r["seed"],r["seat"],r["decks"][::1-2*seat],r["checkpoint"])!=(seed,seat,[a["id"],b["id"]],cp):
                    raise ValueError(file)
                if r["winner"] in (0,1):
                    points[r["decks"][r["winner"]]]+=1
                elif r["winner"] in (None,-1):
                    for i in r["decks"]: points[i]+=.5
                else: raise ValueError(r)
            write_json(OUT/f"points-{n+1}.json",{i:points[i] for i in decks})
    if any(len(history[i])!=ROUNDS for i in decks) or sum(points.values())!=ROUNDS*len(decks):
        raise ValueError("incomplete tournament")
    removed=set(rank(decks,protected,points,history))
    write_json(OUT/"ranking.json",{i:dict(points=points[i],opponents=sorted(history[i]),buchholz=sum(points[j] for j in history[i]),latest=d["latest"],protected=i in protected,removed=i in removed) for i,d in decks.items()})
    file=DATA.with_name("retired.txt")
    if file.exists() and file.read_text().strip() and set(file.read_text().splitlines())!=removed:
        raise ValueError("retirement list changed")
    tmp=file.with_suffix(".pending")
    tmp.write_text("".join(i+"\n" for i in sorted(removed)),encoding="ascii")
    tmp.replace(file)
    print("retired",len(removed))

if __name__=="__main__":
    main()
