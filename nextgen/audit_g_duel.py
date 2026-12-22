"""Audit complete seat pairs and compare paired seed blocks."""
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

root=Path('runs/g-round-robin-v1')
manifest=json.loads((root/'manifest.json').read_bytes())
keys=list(manifest['hashes'])
weights={'rule':.1,'dstcg':.2,'expert':.65,'expert-mirror':.05}
blocks=defaultdict(dict)
for p in root.glob('game-*.json'):
    r=json.loads(p.read_bytes())
    seed,o,a,b=manifest['cases'][int(p.name.split('-')[1])]
    seat=r['seat']
    left,right=r['left'],r['right']
    assert r['seed']==seed and r['opponent']==o
    assert r['decks'][seat]==a['id'] and r['decks'][1-seat]==b['id']
    if o=='duel':
        assert r['labels'][seat]==left and r['labels'][1-seat]==right
    else:
        assert right==o and r['checkpoint']==f"runs/ppo-g-v1/{left.replace('-','/')}.pt"
    block=blocks[left,right][seed] if seed in blocks[left,right] else blocks[left,right].setdefault(seed,{})
    assert seat not in block
    block[seat]=1 if r['winner']==seat else 0 if r['winner'] in (0,1) else .5

rng=np.random.default_rng(42)
def bootstrap(arr):
    return rng.choice(arr,(5000,len(arr))).mean(1)

def ci(x):
    return [round(float(t)*100,2) for t in np.quantile(x,[.025,.975])]

def games(a,b):
    return {s:list(v.values()) for s,v in blocks[a,b].items() if len(v)==2}

report={}
for a,b in combinations(keys,2):
    data=games(a,b)
    if not data: continue
    arr=np.array(list(data.values()))
    report[a+' vs '+b]=[int((arr==x).sum()) for x in (1,0,.5)]+[ci(bootstrap(arr.mean(1)))]
print(report)
if all(len(games(a,o))==n for a in keys for o,n in zip(weights,[100,100,250,50])):
    for a in keys:
        counts={o:sum(v.count(1) for v in games(a,o).values()) for o in weights}
        score=sum(weights[o]*counts[o]/(2*len(games(a,o))) for o in weights)
        report[a]=dict(wins=counts,score=round(100*score,3))
        print(a,report[a])
    for a,b in combinations(keys,2):
        diff=np.zeros(5000)
        for o,w in weights.items():
            x,y=games(a,o),games(b,o)
            assert x.keys()==y.keys()
            diff+=w*bootstrap(np.array([(x[s].count(1)-y[s].count(1))/2 for s in x]))
        report[a+' minus '+b]=ci(diff)
        print(a,b,ci(diff))
    assert all(len(games(a,b))==48 for a,b in combinations(keys,2))
    (root/'summary.json').write_text(json.dumps(report,indent=2))
