"""Paired comparison against the original V2 warm start on its held-out seeds."""
import hashlib
import json
from pathlib import Path
from . import v2_eval as arena


def main():
    old = arena.ROOT
    baseline = 'V2-joint-best'
    root = Path('runs/v2-ppo-v2')
    report = json.loads((root/'summary.json').read_bytes())
    if report['games'] != 10000 or sum(x['decisions'] for x in report['metrics']) != 324349:
        raise ValueError('incomplete PPO pass')
    manifest = json.loads((old/'manifest.json').read_bytes())
    base = manifest['models'][baseline]
    if hashlib.sha256(Path(base['path']).read_bytes()).hexdigest() != base['sha256']:
        raise ValueError('baseline changed')
    arena.ROOT = root/'eval'
    arena.MODELS = {'PPO-last': (root/'last.pt').as_posix()}
    arena.main()
    def read(path):
        return {arena.key(r):r for r in map(json.loads,path.read_bytes().splitlines())}
    a = read(old/f'{baseline}.jsonl')
    b = read(arena.ROOT/'PPO-last.jsonl')
    assert a.keys()==b.keys() and len(a)==612
    assert all(a[k]['decks']==b[k]['decks'] and a[k]['agents']==b[k]['agents'] for k in a)
    result = {label:dict(**arena.summarize(list(rows.values())),wins=sum(r['won'] for r in rows.values()),early_end=sum(r['early_end'] for r in rows.values()),high_dice=sum(r['high_dice'] for r in rows.values())) for label,rows in [('before',a),('after',b)]}
    result['gained']=sum(b[k]['won'] and not a[k]['won'] for k in a)
    result['lost']=sum(a[k]['won'] and not b[k]['won'] for k in a)
    arena.write_json(arena.ROOT/'comparison.json', result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
