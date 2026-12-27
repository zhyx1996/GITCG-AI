"""Screen recent lineups on paired seats, then freeze the training roster."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from arena.match import match
from nextgen.ppo_suite import arrange_cards, EXPERTS, DECKS, write_json

def duel(job):
    seed, _, seat, a, b, cp = job
    pair = [a,b][::1-2*seat]
    with TemporaryDirectory() as tmp:
        result,_ = match(['transformer']*2,[arrange_cards(d,seed,i) for i,d in enumerate(pair)],
                         seed,Path(tmp)/'match',headless=True,no_shuffle=True,duel_weights=[cp,cp])
    return dict(seed=seed,seat=seat,decks=result['decks'],winner=result['winner'],won=result['winner']==seat)

class DuelPool:
    def __init__(self,pool):
        self.pool=pool
    def submit(self,fn,job):
        return self.pool.submit(duel,job)

def candidates():
    p=Path('runs/plaza-recent')
    dates={x['id']:int(x['published_at']) for x in json.loads((p/'miyoushe-source.json').read_bytes())['records']}
    return [d for d in map(json.loads,(p/'miyoushe-decks.jsonl').read_bytes().splitlines())
            if max(dates[x.split('/')[1]] for x in d['refs'])>=1796054400]

def screen(run,pool,seeds,root):
    decks=candidates()
    cp='runs/v2-kaveh-02/last.pt'
    jobs=[(seeds[i],'expert',s,d,dict(DECKS[EXPERTS[i%6]]),cp)
          for d in decks for i in range(12) for s in (0,1)]
    rows=run(pool,'screen',jobs)
    jobs=[(seeds[12+i],'duel',s,d,b,cp) for i,d in enumerate(decks)
          for b in decks[i+1:] for s in (0,1)]
    games=run(DuelPool(pool),'duels',jobs)
    ranking=[]
    for d in decks:
        k=d['id']
        vs=[r for r in rows if r['decks'][r['seat']]==k]
        own=[r for r in games if k in r['decks']]
        assert len(vs)==24 and len(own)==2*(len(decks)-1)
        wins=sum(r['won'] for r in vs)
        internal=sum(r['winner']==r['decks'].index(k) for r in own)
        ranking.append(dict(deck=d,expert=wins,internal=internal,score=.6*wins/len(vs)+.4*internal/len(own)))
    ranking.sort(key=lambda x:-x['score'])
    write_json(root/'ranking.json',ranking)
    chosen=[]
    from agents.adapters import SELECTABLE_DECKS
    used={tuple(sorted(SELECTABLE_DECKS['kaveh']['characters']))}
    for item in ranking:
        team=tuple(sorted(item['deck']['characters']))
        if team not in used:
            chosen.append(item['deck'])
            used.add(team)
        if len(chosen)==6:break
    assert len(chosen)==6
    write_json(root/'selected.json',chosen)
