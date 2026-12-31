"""Resumable V2 online PPO. One immutable behavior checkpoint per rollout."""
import os
import sys

# Set before importing matching, inference or training modules. Spawned workers inherit it.
if __name__ == "__main__":
    legacy = any(a in sys.argv for a in ("--round2", "--round3", "--round4", "--round5"))
    os.environ["GITCG_RULES"] = "v7.2.0" if legacy else "v7.3.0"

import argparse
import hashlib
from . import mcp_transformer
import json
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
FIFTH = False
SPECIAL = None
MULTI = None
LEAGUE = None
V3 = False
V31 = False
V32 = False
V33 = False
CONTINUE_V33 = False
MARGINAL_BC = False
DICE_WARMUP = False
STAGE_B = False
C1 = False
C2 = False
ADAPT = None
ADAPT_RUN = False


def curriculum(arena, rng):
    from .ppo_suite import EXPERTS, DECKS, choose_deck
    if MULTI:
        from agents.adapters import SELECTABLE_DECKS
        decks = [dict(MULTI[i % len(MULTI)]) for i in range(162)]
        decks += [dict(rng.choice(MULTI)) for _ in range(4)]
        decks += [dict(SELECTABLE_DECKS['kaveh']) for _ in range(51)]
        decks += [choose_deck(rng, arena, 'arena', None) for _ in range(39)]
        rng.shuffle(decks)
        return decks
    frequent = sorted(arena.teams, key=lambda team: (-len(arena.teams[team]), team))[:40]
    presets = [dict(DECKS[rng.choice(EXPERTS)]) for _ in range(51)]
    popular = [dict(rng.choice(arena.teams[rng.choice(frequent)])) for _ in range(77)]
    decks = presets + popular + [choose_deck(rng, arena, 'arena', None) for _ in range(128)]
    rng.shuffle(decks)
    return decks


def schedule(n, arena):
    if V32:
        from . import v32_pool
        from .deck_league import retired_before
        if C1:
            yield from v32_pool.focus_jobs(n, weights, SEED, v32_pool.roster(MULTI), rotate=C2)
            return
        yield from v32_pool.schedule(n, arena, weights, SEED, v32_pool.roster(MULTI),
                                     retired_before(ROOT,n), strong=V33, stage_b=STAGE_B)
        return
    if LEAGUE:
        from .v2_league import schedule as league_jobs
        yield from league_jobs(n, arena, weights, SEED, MULTI, LEAGUE, HISTORY)
        return
    rng = random.Random(SEED + n)
    labels = collect.weighted_pool(SIZE)
    rng.shuffle(labels)
    learners = curriculum(arena, rng) if FOURTH else None
    if FIFTH:
        from .ppo_suite import DECKS, EXPERTS
        rivals = ['raiden']*38 + ['ailin']*38 + [k for k in EXPERTS if k not in ('raiden','ailin')]*13
        rng.shuffle(rivals)
    for i, label in enumerate(labels):
        idx = n * SIZE + i
        job = collect.schedule_job(idx, label, rng, arena)
        if FOURTH:
            job['decks'][0] = learners[i]
        if SPECIAL:
            job['decks'][0] = dict(SPECIAL)
        if FIFTH and label == 'expert':
            job['decks'][1] = dict(DECKS[rivals.pop()])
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
    if len(jobs) != SIZE:
        raise ValueError("incomplete rollout schedule")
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
        if V33:
            validate_rollout(job, g)
    return games


def validate_rollout(job, game):
    from .audit_rollouts import validate_choice
    retry = game.get("retry", 0)
    decks = [d["id"] for d in job["decks"]][::1-2*job["seat"]]
    if (type(retry) is not int or not 0 <= retry < 5
            or game["seed"] != job["seed"] + retry*1000003
            or game["decks"] != decks
            or not game.get("actions")
            or any(game[k] != job[k] for k in ("label", "opponent", "rival", "seat", "index"))
            or game["agents"][job["seat"]] != "transformer"
            or game["winner"] not in (0, 1, None)
            or game["outcome"] != (.5 if game["winner"] is None else float(game["winner"] == job["seat"]))
            or any(r.get("sampling_top_p") != 1. or "old_logp" not in r
                   or "card_details" not in r or "own_modifiers" not in r
                   or r.get("outcome") != game["outcome"] for r in game["actions"])):
        raise ValueError("trajectory does not match V3.3 manifest")
    for row in game["actions"]:
        try:
            validate_choice(row)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError("invalid decision in V3.3 manifest") from exc


def assess(pool, arena, n, final=False):
    folder = ROOT/('heldout' if final else 'stage')
    folder.mkdir(exist_ok=True)
    path = folder/f'{n:02}.json'
    sha = digest(weights(n))
    base = FINAL if final else STAGE + (n*1000 if MULTI else 0)
    if path.exists():
        data = json.loads(path.read_bytes())
        if data['sha'] != sha or data.get('seed_base') != base:
            raise RuntimeError('eval weights or seeds changed')
        if V33 and final and not data.get("focus_rows"):
            raise RuntimeError("missing V3.3 focus evaluation")
        return data['summary']
    pairs = (126 if final else 42) if MULTI else (100 if final else 12)
    jobs = evaluation_jobs(arena, str(weights(n)), 1, pairs, True, base=base)
    if MULTI:
        from agents.adapters import SELECTABLE_DECKS
        roster = [*MULTI, SELECTABLE_DECKS['kaveh']]
        jobs = [(seed, opp, seat, dict(roster[(seed-base)%len(roster)]), rival, cp)
                for seed, opp, seat, _, rival, cp in jobs if opp != 'expert-mirror'
                and (final or opp == 'expert' or seed-base < 14)]
        if final:
            from .multi_audit import extend
            extend(jobs, arena, roster, base, str(weights(n)))
            if V33:
                from .multi_audit import additional_pairs
                jobs.extend(additional_pairs(MULTI, base, str(weights(n))))
    elif SPECIAL:
        # Only the learner uses this community deck. The expert has no mirror script.
        jobs = [(seed, opp, seat, dict(SPECIAL), rival, cp)
                for seed, opp, seat, _, rival, cp in jobs if opp != 'expert-mirror']
    elif FIFTH and final:
        jobs = [j for j in jobs if j[1]!='expert-mirror']
        jobs.extend(evaluation_jobs(arena,str(weights(n)),20,0,True,base=FINAL))
    cache = folder/f'{n:02}-{sha}.partial'
    cache.mkdir(exist_ok=True)
    rows, pending = [], {}
    for j in jobs:
        key = hashlib.sha256(json.dumps(j,sort_keys=True,default=str).encode()).hexdigest()
        file = cache/f'{key}.json'
        if file.exists():
            rows.append(json.loads(file.read_bytes()))
        else:
            pending[pool.submit(eval_play,j)] = (j,file)
    for attempt in range(3):
        retry = {}
        for future in as_completed(pending):
            job,file = pending[future]
            row = future.result()
            if row.get('engine_error'):
                if attempt == 2 or 'Script execution timed out' not in row['error']:
                    raise RuntimeError(row)
                print('retry timeout',job[:3],flush=True)
                retry[pool.submit(eval_play,job)] = (job,file)
                continue
            write_json(file,row)
            rows.append(row)
            if len(rows)%50 == 0:
                print(folder.name,n,len(rows),len(jobs),flush=True)
        pending = retry
        if not pending:
            break
    rows.sort(key=lambda r:(r['opponent'],r['seed'],r['seat']))
    extra = {}
    if V33 and final:
        focus = [r for r in rows if r["seed"] >= base+4000]
        rows = [r for r in rows if r["seed"] < base+4000]
        expected = {(s, seat, d["id"], rival["id"]) for s, _, seat, d, rival, _ in
                    additional_pairs(MULTI, base, str(weights(n)))}
        actual = {(r["seed"], r["seat"], *r["decks"][::1-2*r["seat"]]) for r in focus}
        if actual != expected or len(focus) != len(expected):
            raise ValueError("focus evaluation pairing mismatch")
        extra["focus_rows"] = focus
    if SPECIAL or MULTI:
        summary = {}
        for kind in ('expert', 'dstcg', 'rule'):
            group = [r for r in rows if r['opponent'] == kind]
            wins = sum(r['won'] for r in group)
            summary[kind] = dict(wins=wins, games=len(group), win_rate=wins/len(group))
        summary['score'] = sum(summary[k]['win_rate']*w for k,w in
                               [('expert', .70), ('dstcg', .20), ('rule', .10)])
    else:
        summary = summarize(rows)
    if extra:
        from collections import Counter
        counts = Counter(r["decks"][r["seat"]] for r in focus)
        wins = Counter(r["decks"][r["seat"]] for r in focus if r["won"])
        summary["focus"] = {key: dict(wins=wins[key], games=count) for key,count in counts.items()}
    write_json(path,dict(sha=sha,summary=summary,rows=rows,seed_base=base,**extra))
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


def run(pool, third=False, heldout=True):
    arena = DeckPool()
    catalog = ADAPT.catalog if ADAPT is not None else train.Catalog()
    expert = ExpertBatches(catalog, 1.)
    expert.marginal_payments = MARGINAL_BC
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
    if V3:
        from .v3 import V3Policy
        if V33:
            from .v33 import V33Policy
            model = V33Policy().cuda().eval()
        elif V32:
            from .v32 import V32Policy
            model = V32Policy().cuda().eval()
        elif V31:
            from .v31 import V31Policy
            model = V31Policy().cuda().eval()
        else:
            model = V3Policy().cuda().eval()
    else:
        model = train.LedgerPolicy().cuda().eval()
    direct_inputs = V33 and json.loads((ROOT/'environment.json').read_bytes()).get('detail_projection') == 'linear-v1'
    if direct_inputs:
        model.enable_direct_inputs()
    if V33 and os.getenv("GITCG_PUBLIC_STEP") == "1":
        model.enable_public_step()
    if V3:
        groups = [[],[]]
        for key,param in model.named_parameters():
            groups[int(not key.startswith(("dynamics.","deck_token.","retention.","payment.","dice_projection.","hand_projection.","detail_gain","detail_projection","step_projection")))].append(param)
        opt = torch.optim.AdamW([dict(params=groups[0],lr=3e-5),dict(params=groups[1],lr=3e-6)],fused=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=6e-6 if FOURTH else 3e-6, fused=True)
    resume = ROOT/'resume.pt'
    metrics = []
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        metrics = state['metrics']
        if V33 and (not metrics or state["index"] != len(metrics) or len(metrics) > ROUNDS or
                    any(r["batch"] != i or r["games"] != i*SIZE for i,r in enumerate(metrics,1))):
            raise RuntimeError("invalid V3.3 resume index")
        opt.load_state_dict(state['optimizer'])
        if digest(weights(len(metrics))) != metrics[-1]['sha']:
            raise RuntimeError('resume mismatch')
        if V33:
            # A power loss after the atomic resume write can leave both mirrors stale.
            link(weights(len(metrics)), ROOT/'last.pt')
            write_json(ROOT/'metrics.json',metrics)
        del state
    elif V33 and (ROOT/"metrics.json").exists():
        raise RuntimeError("missing V3.3 optimizer snapshot")
    if STAGE_B:
        from . import mcp_bc
        expert.mcp_rows, bc_sha = mcp_bc.load(ROOT, metrics)
        if V33:
            expert.human_slots = json.loads((ROOT/"environment.json").read_bytes()).get("human_slots", 1)
            expert.human_rows = [r for r in expert.mcp_rows if r.get("bc_origin") == "human"]
            expert.mcp_rows = [r for r in expert.mcp_rows if r.get("bc_origin") != "human"]
            print("BC human / MCP decisions", len(expert.human_rows), len(expert.mcp_rows), flush=True)
    if DICE_WARMUP and len(metrics) < 2:
        from . import dice_warmup
        demos = dice_warmup.load(START.parent, expert.human_rows)
    state = torch.load(weights(len(metrics)), map_location='cpu', weights_only=True)
    if V33 and not metrics and not CONTINUE_V33:
        model.inherit(state)
    else:
        model.load_state_dict(state)
    del state
    if heldout and FIFTH and not metrics:
        assess(pool, arena, 0, True)
    best, score = 0, -1
    for n in range(ROUNDS+1):
        if V3 and n >= int(os.getenv("V3_STOP_AFTER_BATCH", str(ROUNDS+1))):
            print("V3 pilot paused at batch", n, flush=True)
            return
        if FOURTH and time.time() > float(os.getenv('V2_END','inf')):
            print('session budget reached, saved through',len(metrics),flush=True)
            return
        sparse = V31 or V32 or ADAPT_RUN
        if n % (2 if SPECIAL else 16 if sparse else 4) == 0 or (sparse and n == 4):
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
        collected = time.time()
        if V32:
            from .deck_league import record
            from .v32_pool import legacy_pool, roster
            protected = roster(MULTI)
            if C1:
                from .v32_pool import focus_pool
                protected += [d for d, _ in focus_pool(protected)]
            record(ROOT, n+1, games, legacy_pool(arena, protected),
                   parent=START.parent if CONTINUE_V33 else None)
        # A completed batch is durable even if the following update is
        # interrupted. On resume, reuse its files; only rollouts that are
        # still missing from the frozen manifest are sampled again.
        if n == 0:
            games.extend(extra)
        if V3:
            # Hold the inherited trunk fixed for the first rollout. Resume uses n too.
            model.requires_grad_(False)
            for branch in (model.dynamics, model.deck_token, model.retention, model.value):
                branch.requires_grad_(True)
            if V31:
                model.payment.requires_grad_(True)
            if V32:
                model.dice_projection.requires_grad_(True)
            if V33:
                model.hand_projection.requires_grad_(True)
                if hasattr(model, "step_projection"):
                    model.step_projection.requires_grad_(True)
                (model.detail_projection if direct_inputs else model.detail_gain).requires_grad_(True)
            if ADAPT_RUN:
                model.text.requires_grad_(True)
            if n or ADAPT_RUN:
                for branch in (model.encoder[-2:],model.decoder,model.policy,model.action_num,
                               model.verb,model.phase,model.query,model.target_step):
                    branch.requires_grad_(True)
        rows = [r for g in games for r in g['actions']]
        value_start = time.time()
        values, err = train.values_for(model,rows,catalog,'cuda',96)
        adv = advantages(games,values)
        value_end = time.time()
        random.seed(SEED+n)
        expert.reset(SEED+n)
        rng = random.Random(SEED+n)
        dice_rng = random.Random(SEED+n+70000)
        def imitation(policy):
            if DICE_WARMUP and n < 2:
                return expert(policy) + (0.5 if n == 0 else 0.25)*dice_warmup.loss(policy,catalog,demos,dice_rng)
            if third or rng.random() < .8:
                return expert(policy)
            group = rng.sample(dsh,32)
            x = train.expand(getattr(policy, "batch_inputs", train.ledger_batch)(group,catalog,indexed=True),catalog,'cuda')
            return F.cross_entropy(policy(**x)[0],torch.tensor([r['chosen'] for r in group],device='cuda'))
        bc = .01 if third else .01 + .01*max(0,1-n/32)
        if V32:
            from .v32_pool import warmup
            warmup(opt,n)
            applied_lr = [g["lr"] for g in opt.param_groups]
        passes = []
        update_start = time.time()
        for _ in range(2 if FOURTH else 1):
            stats = train.update(model,opt,rows,adv,catalog,'cuda',256,.10,
                                 imitation=imitation,bc_weight=bc,clip=.10 if FOURTH else .2,
                                 kl_limit=.003 if FOURTH else None, stage_b=STAGE_B)
            passes.append(dict(stats))
            if stats.get('stopped'):
                break
        update_end = time.time()
        if FOURTH:
            stats['passes'] = passes
        if stats['kl'] > .003 or stats.get('stopped'):
            for params in opt.param_groups:
                if V32:
                    params["warmup_base"] = max(1e-6,params["warmup_base"]*.5)
                params['lr'] = max(1e-6,params['lr']*.5) if FOURTH else params['lr']*.5
        if V32:
            stats["applied_lr"] = applied_lr
            warmup(opt,n+1)
        stats['next_lr'] = opt.param_groups[0]['lr']
        torch.save(model.state_dict(),weights(n+1))
        record = dict(batch=n+1,games=(n+1)*SIZE,decisions=len(rows),error=err,bc_weight=bc,
                      brier=sum((v-r['outcome'])**2 for v,r in zip(values,rows))/len(rows),
                      sha=digest(weights(n+1)),seconds=round(time.time()-start,1),**stats)
        record["timing_seconds"] = dict(collection=round(collected-start, 3),
                                        values_and_gae=round(value_end-value_start, 3),
                                        update=round(update_end-update_start, 3))
        if V3:
            from collections import Counter
            record["phase_counts"] = dict(Counter(r["phase"] for r in rows))
        record['mcp_games'] = len(games)-SIZE
        if STAGE_B and bc_sha:
            record.update(mcp_bc_sha=bc_sha, mcp_bc_samples=expert.mcp_count)
            expert.mcp_count = 0
            if V33:
                record["human_bc_samples"] = expert.human_count
                expert.human_count = 0
        metrics.append(record)
        train.save_state(resume,model,opt,n+1,metrics)
        link(weights(n+1),ROOT/'last.pt')
        write_json(ROOT/'metrics.json',metrics)
        print(record,flush=True)
        torch.cuda.empty_cache()
    results = {i:assess(pool,arena,i,True) for i in sorted({0,best,ROUNDS})} if heldout else {}
    if MULTI and heldout:
        from .multi_audit import audit
        write_json(ROOT/'acceptance.json', audit(ROOT/'heldout', MULTI, results, arena))
    write_json(ROOT/'summary.json',dict(best=best,heldout=results,metrics=metrics))
    if heldout and MULTI and ADAPT is not None and STAGE_B:
        from .opponent import publish
        publish(ROOT, ROUNDS)
    print('complete',results,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--round2', action='store_true')
    group.add_argument('--round3', action='store_true')
    group.add_argument('--round4', action='store_true')
    group.add_argument('--round5', action='store_true')
    group.add_argument('--kaveh', action='store_true')
    group.add_argument('--kaveh-10k', action='store_true')
    group.add_argument("--v32-c2", type=Path)
    group.add_argument("--v32-c1", type=Path)
    group.add_argument("--v32-b",type=Path,metavar="V32_ADAPTED_LAST")
    group.add_argument("--v33",type=Path,metavar="C2_OR_V33_LAST")
    group.add_argument("--v32",type=Path,metavar="MIGRATED_CHECKPOINT")
    group.add_argument("--v31",type=Path,metavar="MIGRATED_CHECKPOINT")
    group.add_argument("--v3-pilot",type=Path,metavar="WARM_CHECKPOINT")
    group.add_argument("--v3-full",type=Path,metavar="WARM_CHECKPOINT",
                       help="4096-game V3 run with separate seeds and checkpoints")
    group.add_argument('--multi', action='store_true')
    group.add_argument('--league', action='store_true')
    parser.add_argument("--adapt-bge", choices=("last2", "full", "stock"))
    parser.add_argument("--check-adapt", action="store_true")
    parser.add_argument("--dice-warmup", action="store_true")
    parser.add_argument("--marginal-bc", action="store_true",
                        help="V3.3: train imitation on action probability summed over legal payments")
    parser.add_argument("--local-bc", type=Path,
                        help="V3.3: use a validated local demonstration snapshot for a new run")
    parser.add_argument("--public-step", action="store_true")
    args = parser.parse_args()
    ADAPT_RUN = bool(args.adapt_bge)
    if args.check_adapt and not ADAPT_RUN:
        parser.error("--check-adapt requires --adapt-bge")
    V33 = args.v33 is not None
    if args.marginal_bc and not V33:
        parser.error("--marginal-bc requires --v33")
    MARGINAL_BC = args.marginal_bc
    DICE_WARMUP = args.dice_warmup
    v33_parents = {"v33-hand-01": 2, "v33-ppo-02": 3, "v33-ppo-03": 4, "v33-ppo-04": 5, "v33-ppo-05": 6}
    CONTINUE_V33 = V33 and args.v33.parent.name in v33_parents and args.v33.parent.resolve() == (Path("runs") / args.v33.parent.name).resolve()
    if args.public_step and not (CONTINUE_V33 and ADAPT_RUN):
        parser.error("--public-step requires V3.3 continuation and BGE adaptation")
    os.environ["GITCG_PUBLIC_STEP"] = "1" if args.public_step else "0"
    if args.local_bc and (not CONTINUE_V33 or not args.local_bc.is_dir()):
        parser.error("--local-bc requires a V3.3 continuation and a snapshot directory")
    if DICE_WARMUP and not (CONTINUE_V33 and MARGINAL_BC and args.adapt_bge):
        parser.error("dice warmup requires V33 continuation, adaptation and marginal BC")
    # V3.3 inherits the C2 curriculum, C1 focus pool and stage B losses.
    C2 = V33 or args.v32_c2 is not None
    C1 = C2 or args.v32_c1 is not None
    STAGE_B = C1 or args.v32_b is not None
    if C2 and args.adapt_bge != "full":
        parser.error("--v32-c2 / --v33 requires --adapt-bge full")
    if STAGE_B and not C2 and args.adapt_bge != "last2":
        parser.error("--v32-b requires --adapt-bge last2")
    if ADAPT_RUN and not (args.v3_full or args.v32 or V33 or STAGE_B):
        parser.error("--adapt-bge requires --v3-full or --v32")
    V31 = args.v31 is not None
    V32 = args.v32 is not None or V33 or STAGE_B
    sixth = not legacy
    if args.round3:
        ROOT = Path('runs/v2-online-03')
        START = Path('runs/v2-online-02/last.pt')
        HISTORY = (*HISTORY, 'runs/v2-online-02/best.pt', str(START))
        SEED, ROUNDS = 65432100, 32
        STAGE, FINAL = 65632100, 65932100
    if args.round4 or args.round5 or sixth:
        FOURTH = True
        os.environ.setdefault('V2_CACHE_INFERENCE', '1')
        ROOT = Path('runs/v2-online-04')
        START = Path('runs/v2-online-03/last.pt')
        HISTORY = ('runs/ppo-g-v1/G1/best.pt','runs/h1-10000/best.pt','runs/v2-online-02/last.pt',str(START))
        collect.POOL_WEIGHTS = dict(expert=40,history=20,recent=20,openshen=10,dstcg=5,rule=5)
        SEED, ROUNDS = 76432100, 64
        STAGE, FINAL = 76632100, 76932100
    if args.round5 or sixth:
        FIFTH = True
        ROOT = Path('runs/v2-online-05')
        START = Path('runs/v2-online-04/last.pt')
        HISTORY = (*HISTORY, str(START))
        collect.POOL_WEIGHTS = dict(expert=50,history=20,recent=15,openshen=10,dstcg=5)
        SEED, STAGE, FINAL = 86432100, 86632100, 86932100
    if sixth:
        ROOT = Path("runs/v2-online-06")
        START = Path("runs/v2-online-05/last.pt")
        HISTORY = (*HISTORY, str(START))
        SEED, STAGE, FINAL = 96432100, 96632100, 96932100
        if args.multi or args.v3_pilot or args.v3_full or V31 or V32:
            ROOT = Path('runs/v2-multi-01')
            START = Path('runs/v2-kaveh-02/last.pt')
            HISTORY = (*HISTORY, str(START), 'runs/v2-kaveh-02/best.pt')
            MULTI = json.loads(Path('runs/kaveh-check-02/selected.json').read_bytes())
            if len(MULTI) != 6 or SIZE != 256:
                raise ValueError('unexpected multi roster or batch size')
            SEED, STAGE, FINAL = 126432100, 126632100, 126932100
        if args.v3_pilot or args.v3_full or V31 or V32:
            V3 = True
            START = args.v3_pilot or args.v3_full or args.v31 or args.v32 or args.v33 or args.v32_b or args.v32_c1 or args.v32_c2
            ROOT = Path("runs/v3-online-pilot")
            SEED, STAGE, FINAL, ROUNDS = 156432100, 156632100, 156932100, 4
            if args.v3_full:
                ROOT = Path("runs/v3-online-full01")
                SEED, STAGE, FINAL, ROUNDS = 176432100, 176632100, 176932100, 16
            if V31:
                ROOT = Path("runs/v31-online-01")
                SEED, STAGE, FINAL, ROUNDS = 196432100, 196632100, 196932100, 64
            if V32:
                ROOT = Path("runs/v32-online-01")
                SEED, STAGE, FINAL, ROUNDS = 216432100, 216632100, 216932100, 64
            HISTORY = (*HISTORY,"runs/v2-multi-01/last.pt")
        if args.league:
            parent = Path('runs/v2-multi-01')
            report = json.loads((parent/'summary.json').read_bytes())
            audit = json.loads((parent/'acceptance.json').read_bytes())
            START = parent/'last.pt'
            if (report['metrics'][-1]['games'] != 16384 or '64' not in audit
                    or digest(START) != report['metrics'][-1]['sha']):
                raise RuntimeError("multi-deck run incomplete or inconsistent")
            MULTI = json.loads((parent/'environment.json').read_bytes())['roster']
            ranking = json.loads(Path('runs/kaveh-check-02/ranking.json').read_bytes())
            LEAGUE = [r['deck'] for r in ranking if r['deck']['id'] not in {d['id'] for d in MULTI}]
            if len(MULTI)!=6 or len(LEAGUE)!=20:
                raise RuntimeError('unexpected roster')
            ROOT = Path('runs/v2-league-01')
            HISTORY = ('runs/v2-online-05/last.pt','runs/v2-kaveh-02/last.pt',
                       'runs/v2-kaveh-02/best.pt',str(parent/'best.pt'),str(START))
            SEED, STAGE, FINAL, ROUNDS = 136432100, 136632100, 136932100, 128
        if args.kaveh or args.kaveh_10k:
            from agents.adapters import SELECTABLE_DECKS
            SPECIAL = SELECTABLE_DECKS['kaveh']
            ROOT = Path('runs/v2-kaveh-01')
            ROUNDS = 16
            SEED, STAGE, FINAL = 106432100, 106632100, 106932100
            if args.kaveh_10k:
                ROOT = Path('runs/v2-kaveh-02')
                START = Path('runs/v2-kaveh-01/last.pt')
                HISTORY = (*HISTORY, str(START))
                SIZE, ROUNDS = 250, 40
                SEED, STAGE, FINAL = 116432100, 116632100, 116932100
        from .catalog import CACHE73, ASSETS
        from .ledger import skill_effects
        from arena.match import RULES
        if RULES != train.Catalog().rules or RULES != "v7.3.0":
            raise RuntimeError("training rules mismatch")
        skill_effects(True)
        if ADAPT_RUN:
            from .adapt_cache import AdaptCache
            if V33 or STAGE_B:
                ROOT = Path("runs/v32-b-01" if C1 else "runs/v32-adapt-01-last2")
                if C2 and START.parent.resolve() == Path("runs/v32-c1-01").resolve():
                    ROOT = Path("runs/v32-c1-01")
                if V33:
                    ROOT = args.v33.parent if CONTINUE_V33 else Path("runs/v32-c2-01")
                source_root = ROOT
                parent = json.loads((ROOT/"environment.json").read_bytes())
                if len(json.loads((ROOT/"metrics.json").read_bytes())) != parent["rounds"]:
                    raise ValueError(f"{ROOT} training incomplete")
            if digest(START) != json.loads((ROOT/"metrics.json").read_bytes())[-1]["sha"]:
                raise ValueError(f"expected Last from {ROOT}")
            if V33:
                if not (ROOT/"summary.json").exists():
                    raise ValueError("C2 evaluation incomplete")
                if CONTINUE_V33:
                    from .opponent import verified
                    if not verified(ROOT, 16, None):
                        raise ValueError("unverified V3.3 parent")
                    cycle = v33_parents[ROOT.name]
                    ROOT = Path(f"runs/v33-ppo-{cycle:02}")
                    SEED = 356432100 + (cycle - 1) * 20000000
                    STAGE, FINAL, ROUNDS = SEED + 200000, SEED + 500000, 16
                else:
                    ROOT = Path("runs/v33-hand-01")
                    SEED, STAGE, FINAL, ROUNDS = 356432100, 356632100, 356932100, 16
            elif C2:
                if not (ROOT/"summary.json").exists():
                    raise ValueError(f"{ROOT} evaluation incomplete")
                ROOT = Path("runs/v32-c2-01")
                SEED, STAGE, FINAL, ROUNDS = 336432100, 336632100, 336932100, 64
            elif C1:
                ROOT = Path("runs/v32-c1-01")
                SEED, STAGE, FINAL, ROUNDS = 316432100, 316632100, 316932100, 32
            elif STAGE_B:
                ROOT = Path("runs/v32-b-01")
                SEED, STAGE, FINAL, ROUNDS = 296432100, 296632100, 296932100, 64
            elif V32:
                ROOT = Path("runs") / ("v32-adapt-01-" + args.adapt_bge)
                SEED, STAGE, FINAL, ROUNDS = 256432100, 256632100, 256932100, 16
            else:
                ROOT = Path("runs") / ("v3-adapt-01-" + args.adapt_bge)
                SEED, STAGE, FINAL = 236432100, 236632100, 236932100
            if args.adapt_bge != "stock":
                ADAPT = AdaptCache(Path("runs/bge-formal01")/args.adapt_bge/"pilot.pt", ROOT, START)
            if STAGE_B and (V33 or not C2) and ADAPT.sha != parent["cards"]:
                raise ValueError("Adaptation must retain parent card vectors")
            if int(os.getenv("V2_BATCH", "8")) < 2:
                raise ValueError("require V2_BATCH >= 2")
        stamp = ROOT/"environment.json"
        env = dict(rules=RULES, start=digest(START), cards=digest(CACHE73),
                   definitions=digest(ASSETS/"piovium-7.3.tar.gz"))
        if MULTI:
            env.update(roster=MULTI, rounds=ROUNDS, seed=SEED)
        if V32:
            from . import v32_pool
            env.update(screening="legacy-pre7-v1",training_decks=v32_pool.roster(MULTI),opponents=v32_pool.B_COUNTS if STAGE_B else v32_pool.STRONG_COUNTS if V33 else v32_pool.COUNTS,
                       history={p:digest(Path(p)) for p in v32_pool.HISTORY},
                       warmup=list(v32_pool.WARMUP))
        if LEAGUE:
            from .v2_league import PAIRS
            env.update(extra=LEAGUE,pairs=PAIRS,history={p:digest(Path(p)) for p in HISTORY})
        if SPECIAL:
            env.update(deck=SPECIAL, rounds=ROUNDS, seed=SEED)
        if ADAPT_RUN:
            env.update(base_cards=env["cards"], cards=ADAPT.sha if ADAPT else env["cards"],
                       arm=args.adapt_bge, stage=STAGE, final=FINAL,
                       history={p:digest(Path(p)) for p in (v32_pool.B_HISTORY if STAGE_B else v32_pool.HISTORY if V32 else HISTORY)})
            if V33:
                env["v33_patch"] = ADAPT.catalog.patch_sha
                if DICE_WARMUP:
                    env["dice_warmup"] = "conditional-v1-two-batches"
                if MARGINAL_BC:
                    env["imitation"] = "marginal-payments-v1"
            if STAGE_B:
                env.update(forecast_weights=train.B_WEIGHTS, early_round=train.EARLY_ROUND)
            if C1:
                if C2:
                    env.update(history_rotation="two-per-batch-v1", parent_cards=parent["cards"], parent_run=source_root.name)
                snapshot = source_root/"mcp-bc.json.z"
                if CONTINUE_V33:
                    if env["v33_patch"] != parent["v33_patch"] or digest(snapshot) != parent["mcp_source"]:
                        raise ValueError("V3.3 parent inputs changed")
                    if args.local_bc:
                        from .local_bc import select_snapshot
                        from .mcp_bc import load as validate_bc
                        snapshot = select_snapshot(ROOT, source_root, args.local_bc)
                        validate_bc(snapshot.parent, [])
                        env["local_bc"] = "verified-import-v1"
                elif V33:
                    from .local_bc import select_snapshot
                    snapshot = select_snapshot(ROOT, source_root)
                env.update(training_decks=[[d, c] for d,c in v32_pool.focus_pool(v32_pool.roster(MULTI))],
                           screening="curated-only", opponents=v32_pool.C1_COUNTS, mcp_source=digest(snapshot))
            if CONTINUE_V33 and (not stamp.exists() or "detail_projection" in json.loads(stamp.read_bytes())):
                env["detail_projection"] = "linear-v1"
                env["human_slots"] = 3
            if ROOT.exists() and not stamp.exists() and any(ROOT.iterdir()):
                raise ValueError("unidentified adaptation output")
        if args.public_step:
            env["public_step"] = "visible-characters-v1"
        if stamp.exists() and json.loads(stamp.read_bytes()) != env:
            raise RuntimeError("training environment changed")
        if args.check_adapt:
            print(ROOT, env["cards"], env["start"])
            sys.exit(0)
        ROOT.mkdir(parents=True,exist_ok=True)
        write_json(stamp,env)
        if C1:
            import shutil
            target = ROOT/snapshot.name
            if not target.exists() or (V33 and digest(target) != env["mcp_source"]):
                pending = target.with_suffix(".pending")
                shutil.copyfile(snapshot, pending)
                if digest(pending) != env["mcp_source"]:
                    raise ValueError("imitation snapshot changed during copy")
                pending.replace(target)
            if digest(target) != env["mcp_source"]:
                raise ValueError("C1 imitation snapshot mismatch")
        print(env,flush=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    os.environ['GI_TCG_INFERENCE_DEVICE']='cuda'
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(),flush=True)
    with rollout_pool(int(os.getenv('V2_WORKERS', '8' if FOURTH else '7')), worker_device,
                      limit=int(os.getenv('V2_BATCH', '8' if FOURTH else '1')),
                      wait_ms=float(os.getenv('V2_WAIT_MS', '0')), adapt=ADAPT) as pool:
        run(pool,args.round3 or FOURTH, heldout=not args.kaveh_10k and not (
            V3 and int(os.getenv("V3_STOP_AFTER_BATCH", str(ROUNDS+1))) <= ROUNDS))
