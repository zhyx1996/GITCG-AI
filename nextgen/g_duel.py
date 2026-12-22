"""G-series blind test and paired round robin. Resume by rerunning."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import random
import torch
from arena.match import match, DECKS
from arena.pool import DeckPool
from .ppo_suite import EXPERTS, choose_deck, eval_play, arrange_cards
from .recheck import save

OUT = Path('runs/g-round-robin-v1')
CP = {f'{g}-{v}':f'runs/ppo-g-v1/{g}/{v}.pt' for g in ('G1','G2') for v in ('best','last')}


def schedule():
    rng = random.Random(39087562)
    arena = DeckPool()
    cases = []
    for k in range(48):
        deck = choose_deck(rng, arena, 'arena', None)
        cases.append((39087562+k,'duel',deck,deck))
    for o,n in [('expert',250),('dstcg',100),('rule',100),('expert-mirror',50)]:
        for i in range(n):
            b = DECKS[EXPERTS[i%6]]
            a = b if o=='expert-mirror' else choose_deck(rng,arena,'arena',None)
            cases.append((39087562+len(cases),o,a,b))
    return cases


def play(job):
    seed,kind,a,b,left,right,seat = job
    assert torch.cuda.is_available()
    if kind=='duel':
        labels = [left,right][::1-2*seat]
        with TemporaryDirectory() as tmp:
            r,_ = match(['transformer']*2,[arrange_cards(a,seed,i) for i in (0,1)],
                        seed,Path(tmp)/'match',headless=True,no_shuffle=True,
                        duel_weights=[CP[k] for k in labels])
        assert all('checkpoint/top-p' in m for m in r['methods'])
        r.update(labels=labels,seat=seat,opponent=kind)
    else:
        r = eval_play((seed,kind,seat,a,b,CP[left]))
        if r.get('engine_error'):
            raise RuntimeError(str(r))
    return dict(r,left=left,right=right)


def main():
    os.environ['GI_TCG_INFERENCE_DEVICE']='cuda'
    OUT.mkdir(exist_ok=True)
    cases = schedule()
    hashes = {k:sha256(Path(v).read_bytes()).hexdigest() for k,v in CP.items()}
    assert len(set(hashes.values()))==4
    config = dict(cases=cases,hashes=hashes)
    f = OUT/'manifest.json'
    if f.exists():
        assert json.loads(f.read_bytes())==json.loads(json.dumps(config))
    else:
        save(f,config)
    jobs = {}
    for i,case in enumerate(cases):
        pairs = combinations(CP,2) if case[1]=='duel' else [(k,case[1]) for k in CP]
        for left,right in pairs:
            for seat in (0,1):
                path = OUT/f'game-{i:03}-{left}-{right}-{seat}.json'
                if not path.exists():
                    jobs[path]=(*case,left,right,seat)
    print('pending',len(jobs),flush=True)
    with ProcessPoolExecutor(6) as pool:
        fs = {pool.submit(play,j):p for p,j in jobs.items()}
        for i,future in enumerate(as_completed(fs),1):
            try:
                save(fs[future],future.result())
            except Exception as e:
                print('failed',fs[future],repr(e),flush=True)
            if i%24==0:
                print(i,len(jobs),flush=True)
    assert len(list(OUT.glob('game-*.json')))==4576
    print('complete',flush=True)


if __name__=='__main__':
    main()
