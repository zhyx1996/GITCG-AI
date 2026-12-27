"""Paired expert evaluation for multi-deck PPO. Group uncertainty by seed."""
import json
import random
from collections import defaultdict
from statistics import mean

def extend(jobs, arena, roster, base, cp):
    from .ppo_suite import DECKS, EXPERTS
    rng = random.Random(base + 50000)
    excluded = {tuple(sorted(d['characters'])) for d in roster}
    teams = rng.sample(sorted(set(arena.teams)-excluded), 300)
    # Existing evaluation has 18 pairs per deck. Extend to 84 pairs each.
    for i in range(126, 84*7):
        for seat in (0,1):
            jobs.append((base+i,'expert',seat,dict(roster[i%7]),dict(DECKS[EXPERTS[i%6]]),cp))
    for i,team in enumerate(teams):
        deck = dict(rng.choice(arena.teams[team]))
        for seat in (0,1):
            jobs.append((base+2000+i,'expert',seat,deck,dict(DECKS[EXPERTS[i%6]]),cp))

def compare(before, after):
    if before.keys()!=after.keys():
        raise ValueError('unpaired evaluation')
    groups=defaultdict(list)
    for k,v in before.items():
        groups[k[0]].append(after[k]-v)
    if any(len(x)!=2 for x in groups.values()):
        raise ValueError('missing seat')
    delta=[mean(x) for x in groups.values()]
    rng=random.Random(337)
    boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(2000))
    return dict(games=len(before),before=mean(before.values()),after=mean(after.values()),
                delta=mean(delta),ci95=[boot[50],boot[1950]],decline_signal=boot[1950]<0)

def audit(folder, roster, batches):
    ids=[d['id'] for d in roster]
    def load(n):
        data=json.loads((folder/f'{n:02}.json').read_bytes())
        groups=defaultdict(dict)
        for r in data['rows']:
            if r['opponent']!='expert':
                continue
            seat=r['seat']
            deck=r['decks'][seat]
            key=(r['seed'],seat,deck,r['decks'][1-seat])
            name=deck if deck in ids or deck=='kaveh' else 'random'
            if key in groups[name]:
                raise ValueError('duplicate game')
            groups[name][key]=int(r['won'])
        if len(groups['random'])!=600 or any(len(groups[d])!=168 for d in [*ids,'kaveh']):
            raise ValueError('unexpected evaluation size')
        return groups
    baseline=load(0)
    result={}
    for n in batches:
        if n==0:
            continue
        current=load(n)
        stats={k:compare(baseline[k],current[k]) for k in baseline}
        avg=mean(stats[d]['after'] for d in ids)
        low,high=stats['random']['ci95']
        result[n]=dict(per_deck=stats,new_mean=avg,new_target=avg>=.6,
                       kaveh_target=stats['kaveh']['after']>=.8,
                       random_margin=.05,random_result='pass' if low>=-.05 else
                       'regression' if high<-.05 else 'inconclusive')
    return result
