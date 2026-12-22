"""Paired mirrored NPC benchmark. Run with python -m arena.openshen_eval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from arena.match import DECKS, match


def play(job):
    opponent, deck, seed, seat, checkpoint = job
    names = ['openshen', opponent][::1-2*seat]
    cards = list(DECKS[deck]['cards'])
    random.Random(seed).shuffle(cards)
    decks = [dict(DECKS[deck], cards=cards.copy()) for _ in range(2)]
    with TemporaryDirectory() as tmp:
        report, _ = match(names, decks, seed, Path(tmp)/'game', checkpoint=checkpoint,
                          headless=True, no_shuffle=True)
    winner = report['winner']
    return dict(report, seat=seat, opponent=opponent,
                result='draw' if winner not in (0,1) else 'win' if winner == seat else 'loss')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seeds', type=int, default=3)
    args = p.parse_args()
    opponents = ['rule','dstcg','expert','transformer']
    decks = ['raiden','iansan','moonbloom','mozailu','ailin','consecrated']
    jobs = [(o,d,2809100+1000*j+i,s,args.checkpoint)
            for i in range(args.seeds) for j,d in enumerate(decks)
            for o in opponents for s in (0,1)]
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    scores = {o:dict(win=0,loss=0,draw=0) for o in opponents}
    with (args.out/'games.jsonl').open('w',encoding='utf8') as log, ProcessPoolExecutor(args.workers) as pool:
        for n,game in enumerate(pool.map(play,jobs),1):
            print(json.dumps(game),file=log,flush=True)
            scores[game['opponent']][game['result']] += 1
            if n%24 == 0:
                print(n,len(jobs),scores,flush=True)
    (args.out/'summary.json').write_text(json.dumps(dict(checkpoint_sha256=digest,scores=scores),indent=2))


if __name__ == '__main__':
    main()
