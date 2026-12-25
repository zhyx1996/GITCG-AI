"""Resumable V2 online PPO. One immutable behavior checkpoint per rollout."""
import argparse
import hashlib
from . import mcp_transformer
import json
import os
from pathlib import Path
import random
import shutil
import time
from concurrent.futures import as_completed
from .rollout_pool import rollout_pool

import torch
from torch.nn import functional as F
from . import v2_ppo_collect as collect, v2_ppo_train as train
from .ppo_suite import DeckPool, evaluation_jobs, eval_play, summarize, write_json
from .ppo_bc import ExpertBatches
from .v2_train import DSH, mcp_examples

ROOT = Path('runs/v2-online-02')
START = Path('runs/v2-online-01/last.pt')
SEED = 59422100
SIZE = 256
ROUNDS = 64
HISTORY = (*collect.HISTORY, 'runs/v2-online-01/best.pt', str(START))
STAGE, FINAL = 7234062, 71684519


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(n):
    return ROOT / f'policy-{n:02}.pt' if n else START


def link(src, dst):
    tmp = dst.with_suffix('.copy')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


FOURTH = False


def curriculum(arena, rng):
    from .ppo_suite import EXPERTS, DECKS, choose_deck
    frequent = sorted(arena.teams, key=lambda team: (-len(arena.teams[team]), team))[:40]
    presets = [dict(DECKS[rng.choice(EXPERTS)]) for _ in range(51)]
    popular = [dict(rng.choice(arena.teams[rng.choice(frequent)])) for _ in range(77)]
    decks = presets + popular + [choose_deck(rng, arena, 'arena', None) for _ in range(128)]
    rng.shuffle(decks)
    return decks


def schedule(n, arena):
    rng = random.Random(SEED + n)
    labels = collect.weighted_pool(SIZE)
    rng.shuffle(labels)
    learners = curriculum(arena, rng) if FOURTH else None
    for i, label in enumerate(labels):
        idx = n * SIZE + i
        job = collect.schedule_job(idx, label, rng, arena)
        if FOURTH:
            job['decks'][0] = learners[i]
        job.update(seed=SEED + idx, learner=str(weights(n)))
        if label == 'history':
            job['rival'] = rng.choice(HISTORY)
        if label == 'recent':
            job['rival'] = str(weights(rng.randint(max(0, n-3), n)))
        yield job


def rollout(job):
    for retry in range(5):
        result = collect.play(dict(job, seed=job['seed'] + retry*1000003, retry=retry))
        if not result.get('engine_error'):
            result['rival'] = job['rival']
            return result
    raise RuntimeError(result)


def collect_batch(pool, arena, n):
    folder = ROOT / f'batch-{n+1:02}'
    folder.mkdir(exist_ok=True)
    jobs = list(schedule(n, arena))
    manifest = dict(behavior=digest(weights(n)), jobs=jobs)
    path = folder/'manifest.json'
    if path.exists():
        if json.loads(path.read_bytes()) != json.loads(json.dumps(manifest)):
            raise RuntimeError('rollout plan or behavior changed')
    else:
        write_json(path, manifest)
    paths = [folder/f'{i:03}.json.z' for i in range(SIZE)]
    pending = {pool.submit(rollout, j): p for j,p in zip(jobs, paths) if not p.exists()}
    print('collect', n+1, 'remaining', len(pending), manifest['behavior'][:12], flush=True)
    for i, future in enumerate(as_completed(pending), SIZE-len(pending)+1):
        collect.write_compressed(pending[future], future.result())
        if i%32 == 0:
            print(time.strftime('%H:%M:%S'), 'games', n*SIZE+i, flush=True)
    games = [train.load_game(p) for p in paths]
    for job,g in zip(jobs,games):
        if g['index'] != job['index'] or g['seat'] != job['seat'] or not g['actions']:
            raise ValueError('trajectory mismatch')
    return games


def assess(pool, arena, n, final=False):
    folder = ROOT/('heldout' if final else 'stage')
    folder.mkdir(exist_ok=True)
    path = folder/f'{n:02}.json'
    sha = digest(weights(n))
    if path.exists():
        data = json.loads(path.read_bytes())
        if data['sha'] != sha:
            raise RuntimeError('eval weights changed')
        return data['summary']
    jobs = evaluation_jobs(arena, str(weights(n)), 1, 100 if final else 12,
                           True, base=FINAL if final else STAGE)
    rows = []
    for i, future in enumerate(as_completed([pool.submit(eval_play,j) for j in jobs]),1):
        row = future.result()
        if row.get('engine_error'):
            raise RuntimeError(row)
        rows.append(row)
        if i%50 == 0:
            print(folder.name,n,i,len(jobs),flush=True)
    rows.sort(key=lambda r:(r['opponent'],r['seed'],r['seat']))
    summary = summarize(rows)
    write_json(path,dict(sha=sha,summary=summary,rows=rows))
    print(folder.name,n,summary,flush=True)
    return summary


def advantages(games, values):
    result = []
    for game in games:
        start = len(result)
        end = start+len(game['actions'])
        result.extend(train.gae(values[start:end],game['outcome'],gamma=1.))
    if len(result) != len(values):
        raise ValueError('misaligned values')
    a = torch.tensor(result)
    return ((a-a.mean())/a.std(unbiased=False).clamp_min(1e-6)).tolist()


def worker_device():
    import multiprocessing
    count = torch.cuda.device_count()
    if count:
        torch.cuda.set_device((multiprocessing.current_process()._identity[0]-1) % count)
        print('rollout worker', os.getpid(), 'cuda', torch.cuda.current_device(), flush=True)


def run(pool, third=False):
    arena = DeckPool()
    catalog = train.Catalog()
    expert = ExpertBatches(catalog, 1.)
    dsh = [] if third else [r for split,_,pairs in mcp_examples(DSH) if split=='train' for r,_ in pairs
           if r['outcome']==1 and len(r['legal_actions'])>1]
    extra = []
    if FOURTH:
        assert third
    elif third:
        sha = digest(START)
        extra, held = mcp_transformer.load(sha)
        manifest = dict(start=sha, seed=SEED, rounds=ROUNDS, imitation='expert',
                        archives={a.name:digest(a/'transformer.json.z') for a in mcp_transformer.ARCHIVES},
                        train=[g['game'] for g in extra], validation=[g['game'] for g in held])
        stamp = ROOT/'sources.json'
        if stamp.exists() and json.loads(stamp.read_bytes()) != manifest:
            raise RuntimeError('MCP sources changed')
        write_json(stamp, manifest)
        print('MCP train/held',len(extra),len(held),flush=True)
    else:
        assert len(dsh)==411
    model = train.LedgerPolicy().cuda().eval()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-6 if FOURTH else 3e-6, fused=True)
    resume = ROOT/'resume.pt'
    metrics = []
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        metrics = state['metrics']
        opt.load_state_dict(state['optimizer'])
        if digest(weights(len(metrics))) != metrics[-1]['sha']:
            raise RuntimeError('resume mismatch')
        del state
    model.load_state_dict(torch.load(weights(len(metrics)), map_location='cpu', weights_only=True))
    best, score = 0, -1
    for n in range(ROUNDS+1):
        if FOURTH and time.time() > float(os.getenv('V2_END','inf')):
            print('session budget reached, saved through',len(metrics),flush=True)
            return
        if n%4 == 0:
            result = assess(pool, arena, n)
            if n == 0:
                initial_score = result['score']
            if FOURTH and n == 4 and len(metrics) == 4:
                healthy = (result['score'] >= initial_score - .20 and
                           all(m['error'] < .001 and m['kl'] < .01 and m['entropy'] > .01
                               and m['brier'] < .40 for m in metrics))
                print('1024 game gate', healthy, flush=True)
                if not healthy:
                    write_json(ROOT/'paused.json',dict(reason='pilot',score=result['score']))
                    return
            if result['score'] > score:
                best, score = n, result['score']
                link(weights(best),ROOT/'best.pt')
            write_json(ROOT/'best.json',dict(batch=best,score=score))
        if n < len(metrics) or n == ROUNDS:
            continue
        start = time.time()
        games = collect_batch(pool, arena, n)
        if n == 0:
            games.extend(extra)
        rows = [r for g in games for r in g['actions']]
        values, err = train.values_for(model,rows,catalog,'cuda',96)
        adv = advantages(games,values)
        random.seed(SEED+n)
        expert.reset(SEED+n)
        rng = random.Random(SEED+n)
        def imitation(policy):
            if third or rng.random() < .8:
                return expert(policy)
            group = rng.sample(dsh,32)
            x = train.expand(train.ledger_batch(group,catalog,indexed=True),catalog,'cuda')
            return F.cross_entropy(policy(**x)[0],torch.tensor([r['chosen'] for r in group],device='cuda'))
        bc = .01 if third else .01 + .01*max(0,1-n/32)
        passes = []
        for _ in range(2 if FOURTH else 1):
            stats = train.update(model,opt,rows,adv,catalog,'cuda',256,.10,
                                 imitation=imitation,bc_weight=bc,clip=.10 if FOURTH else .2,
                                 kl_limit=.003 if FOURTH else None)
            passes.append(dict(stats))
            if stats.get('stopped'):
                break
        if FOURTH:
            stats['passes'] = passes
        if stats['kl'] > .003 or stats.get('stopped'):
            opt.param_groups[0]['lr'] = max(1e-6, opt.param_groups[0]['lr']*.5) if FOURTH else opt.param_groups[0]['lr']*.5
        stats['next_lr'] = opt.param_groups[0]['lr']
        torch.save(model.state_dict(),weights(n+1))
        record = dict(batch=n+1,games=(n+1)*SIZE,decisions=len(rows),error=err,bc_weight=bc,
                      brier=sum((v-r['outcome'])**2 for v,r in zip(values,rows))/len(rows),
                      sha=digest(weights(n+1)),seconds=round(time.time()-start,1),**stats)
        record['mcp_games'] = len(games)-SIZE
        metrics.append(record)
        train.save_state(resume,model,opt,n+1,metrics)
        link(weights(n+1),ROOT/'last.pt')
        write_json(ROOT/'metrics.json',metrics)
        print(record,flush=True)
        torch.cuda.empty_cache()
    results = {i:assess(pool,arena,i,True) for i in sorted({0,best,ROUNDS})}
    write_json(ROOT/'summary.json',dict(best=best,heldout=results,metrics=metrics))
    print('complete',results,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--round3', action='store_true')
    parser.add_argument('--round4', action='store_true')
    args = parser.parse_args()
    if args.round3:
        ROOT = Path('runs/v2-online-03')
        START = Path('runs/v2-online-02/last.pt')
        HISTORY = (*HISTORY, 'runs/v2-online-02/best.pt', str(START))
        SEED, ROUNDS = 65432100, 32
        STAGE, FINAL = 65632100, 65932100
    if args.round4:
        FOURTH = True
        os.environ.setdefault('V2_CACHE_INFERENCE', '1')
        ROOT = Path('runs/v2-online-04')
        START = Path('runs/v2-online-03/last.pt')
        HISTORY = ('runs/ppo-g-v1/G1/best.pt','runs/h1-10000/best.pt','runs/v2-online-02/last.pt',str(START))
        collect.POOL_WEIGHTS = dict(expert=40,history=20,recent=20,openshen=10,dstcg=5,rule=5)
        SEED, ROUNDS = 76432100, 64
        STAGE, FINAL = 76632100, 76932100
    ROOT.mkdir(parents=True,exist_ok=True)
    os.environ['GI_TCG_INFERENCE_DEVICE']='cuda'
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(),flush=True)
    with rollout_pool(int(os.getenv('V2_WORKERS', '8' if FOURTH else '7')), worker_device,
                      limit=int(os.getenv('V2_BATCH', '8' if FOURTH else '1')),
                      wait_ms=float(os.getenv('V2_WAIT_MS', '0'))) as pool:
        run(pool,args.round3 or FOURTH)
