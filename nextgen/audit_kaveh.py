"""Validate paired Kaveh runs and summarize the six expert matchups."""
import json
from pathlib import Path
from collections import Counter

root = Path('runs/kaveh-check-02')
def read(label):
    rows = {}
    for path in (root/label).glob('*.json'):
        r = json.loads(path.read_bytes())
        s = r['seat']
        assert r['agents'][s]=='transformer' and r['decks'][s]=='kaveh'
        assert r['checkpoint']==f'runs/v2-kaveh-02/{label}.pt'
        key = r['seed'],s,r['decks'][1-s]
        assert key not in rows
        rows[key] = int(r['winner']==s)
    return rows

if __name__=='__main__':
    a,b = read('last'),read('best')
    assert a.keys()==b.keys() and len(a)==1000
    assert all((seed,1-s,d) in a for seed,s,d in a)
    print('last, best')
    for deck,n in Counter(k[-1] for k in a).items():
        print(deck,n,*(sum(r[k] for k in a if k[-1]==deck) for r in (a,b)))
    print(sum(a.values()),sum(b.values()),Counter((a[k],b[k]) for k in a))
