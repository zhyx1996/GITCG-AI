"""Resumable V2 online PPO. One immutable behavior checkpoint per rollout."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(n):
    return ROOT / f'policy-{n:02}.pt' if n else START


def link(src, dst):
    tmp = dst.with_suffix('.copy')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def schedule(n, arena):
    rng = random.Random(SEED + n)
    labels = collect.weighted_pool(SIZE)
    rng.shuffle(labels)
    for i, label in enumerate(labels):
        idx = n * SIZE + i
        job = collect.schedule_job(idx, label, rng, arena)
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
                           True, base=71684519 if final else 7234062)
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


def run(pool):
    arena = DeckPool()
    catalog = train.Catalog()
    expert = ExpertBatches(catalog, 1.)
    dsh = [r for split,_,pairs in mcp_examples(DSH) if split=='train' for r,_ in pairs
           if r['outcome']==1 and len(r['legal_actions'])>1]
    assert len(dsh)==411
    model = train.LedgerPolicy().cuda().eval()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-6, fused=True)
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
        if n%4 == 0:
            result = assess(pool, arena, n)
            if result['score'] > score:
                best, score = n, result['score']
                link(weights(best),ROOT/'best.pt')
            write_json(ROOT/'best.json',dict(batch=best,score=score))
        if n < len(metrics) or n == ROUNDS:
            continue
        start = time.time()
        games = collect_batch(pool, arena, n)
        rows = [r for g in games for r in g['actions']]
        values, err = train.values_for(model,rows,catalog,'cuda',96)
        adv = advantages(games,values)
        random.seed(SEED+n)
        expert.reset(SEED+n)
        rng = random.Random(SEED+n)
        def imitation(policy):
            if rng.random() < .8:
                return expert(policy)
            group = rng.sample(dsh,32)
            x = train.expand(train.ledger_batch(group,catalog,indexed=True),catalog,'cuda')
            return F.cross_entropy(policy(**x)[0],torch.tensor([r['chosen'] for r in group],device='cuda'))
        bc = .01 + .01*max(0,1-n/32)
        stats = train.update(model,opt,rows,adv,catalog,'cuda',256,.10,imitation=imitation,bc_weight=bc)
        if stats['kl'] > .003:
            opt.param_groups[0]['lr'] *= .5
        stats['next_lr'] = opt.param_groups[0]['lr']
        torch.save(model.state_dict(),weights(n+1))
        record = dict(batch=n+1,games=(n+1)*SIZE,decisions=len(rows),error=err,bc_weight=bc,
                      brier=sum((v-r['outcome'])**2 for v,r in zip(values,rows))/len(rows),
                      sha=digest(weights(n+1)),seconds=round(time.time()-start,1),**stats)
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
    ROOT.mkdir(parents=True,exist_ok=True)
    os.environ['GI_TCG_INFERENCE_DEVICE']='cuda'
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(),flush=True)
    with ProcessPoolExecutor(int(os.environ.get('V2_WORKERS','7'))) as pool:
        run(pool)
