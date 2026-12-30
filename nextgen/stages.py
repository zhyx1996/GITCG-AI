"""Small value, teacher and on-policy experiments; checkpoints are kept separate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import torch
from torch.nn import functional as F
from arena.match import match
from arena.pool import DeckPool
from bridge import require
from .bench_value import load
from .catalog import Catalog
from .features import batch
from .policy import Policy, losses

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chunks(rows, size=64):
    for start in range(0,len(rows),size):
        yield rows[start:start+size]


def inputs(rows,catalog):
    features = batch(rows,catalog,state_only=not rows[0]["legal_actions"])
    return {k:v.to(DEVICE) for k,v in features.items()}


def update(model, optimizer, loss):
    require(torch.isfinite(loss).item(),"invalid loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()


def teacher_split(folder, extra=None):
    games = json.loads((folder/"manifest.json").read_bytes())["games"]
    pairs = {g["game"]:tuple(sorted(g["decks"])) for g in games}
    keys = sorted(set(pairs.values()))
    random.Random(42).shuffle(keys)
    held = set(keys[:max(1,len(keys)//6)])
    train, val = [], []
    for line in (folder/"candidates.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        origin = row.pop("provenance")
        require(origin["agent"]=="llm" and len(row["legal_actions"])>1,"teacher row")
        (val if pairs[origin["game"]] in held else train).append(row)
    require(train and val,"need more pairs")
    fresh = []
    if extra:
        added = json.loads((extra/"manifest.json").read_bytes())["games"]
        new_ids = {g["game"] for g in added}
        require(not new_ids.intersection(pairs),"duplicate teacher games")
        require(not any(tuple(sorted(g["decks"])) in held for g in added),"validation pair repeated")
        for line in (extra/"candidates.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            origin = row.pop("provenance")
            require(origin["game"] in new_ids and origin["agent"]=="llm" and len(row["legal_actions"])>1,
                    "extra teacher row")
            if origin.get("mixed_game"):
                row["policy_only"] = True
            fresh.append(row)
        require(fresh,"empty teacher supplement")
    return train,val,fresh


def action_family(row):
    actions = row.get("legal_actions", [])
    chosen = row.get("chosen", -1)
    if not isinstance(chosen, int) or not 0 <= chosen < len(actions):
        return "invalid"
    return actions[chosen].get("verb", "unknown")


def supervised(model, catalog, args):
    value = args.stage=="value"
    if value:
        games = load(args.data,args.games or 256)
        random.shuffle(games)
        split = max(1,len(games)//8)
        train = [r for g in games[split:] for r in g]
        val = [r for g in games[:split] for r in g]
        print('games',len(games),'held',split,flush=True)
    else:
        train,val,fresh = teacher_split(args.data,args.extra)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("no trainable parameters")
    optimizer = torch.optim.AdamW(trainable,lr=args.lr if args.lr is not None else (1e-5 if value else 3e-5))
    metrics = dict(train=len(train),validation=len(val),history=[])
    if not value and fresh:
        model.eval()
        with torch.no_grad():
            correct = 0
            for group in chunks(fresh):
                scores = model(**inputs(group,catalog))[0]
                correct += sum(i==r["chosen"] for i,r in zip(scores.argmax(-1).tolist(),group))
        metrics.update(fresh=len(fresh),fresh_correct_before=correct,train=len(train)+len(fresh))
        train.extend(fresh)
    validation = [(inputs(group,catalog),group) for group in chunks(val)]
    for epoch in range(4):
        if epoch:
            random.shuffle(train)
            model.train(not (args.head_only or args.split_value))
            for group in chunks(train):
                out = model(**inputs(group,catalog))
                if value:
                    target = out[1].new_tensor([r["outcome"] for r in group])
                    loss = F.binary_cross_entropy_with_logits(out[1],target)
                else:
                    if any(r.get("policy_only") for r in group):
                        baseline = [i for i,r in enumerate(group) if not r.get("policy_only")]
                        targets = torch.tensor([r["chosen"] for r in group],device=DEVICE)
                        loss = F.cross_entropy(out[0],targets)
                        if baseline:
                            aux = losses(tuple(t[baseline] for t in out),[group[i] for i in baseline])
                            loss = loss + (args.value_weight*aux["value"]+args.aux_weight*aux["auxiliary"])*len(baseline)/len(group)
                    else:
                        result = losses(out,group)
                        loss = result["imitation"] + args.value_weight*result["value"] + args.aux_weight*result["auxiliary"]
                update(model,optimizer,loss)
        model.eval()
        total = hits = 0
        families = Counter()
        family_hits = Counter()
        with torch.no_grad():
            for x,group in validation:
                scores,values,_ = model(**x)
                if value:
                    target = values.new_tensor([r["outcome"] for r in group])
                    total += F.binary_cross_entropy_with_logits(values,target,reduction="sum").item()
                    hits += ((values>0)==target.bool()).sum().item()
                else:
                    target = torch.tensor([r["chosen"] for r in group],device=DEVICE)
                    total += F.cross_entropy(scores,target,reduction="sum").item()
                    hits += (scores.argmax(-1)==target).sum().item()
                    for index, row in enumerate(group):
                        family = action_family(row)
                        families[family] += 1
                        family_hits[family] += int(scores[index].argmax().item() == row["chosen"])
        score = total/len(val)
        by_family = {family: {"rows": families[family],
                             "accuracy": family_hits[family] / families[family]}
                     for family in sorted(families)}
        metrics["history"].append(dict(loss=score,accuracy=hits/len(val),by_family=by_family))
        print(epoch,metrics["history"][-1],flush=True)
        if epoch == 0 or score < best:
            best = score
            metrics["selected"] = epoch
            save(model,args.out)
    return metrics


def save(model,folder):
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},folder/"best.pt")


def rollout(job):
    seed,decks,path,*mixed = job
    names = ['transformer']*2
    opts = dict(selfplay=True)
    if mixed:
        seat,opponent,rival = mixed
        names[1-seat] = opponent
        opts = dict(learner=seat,rival=rival)
    with TemporaryDirectory() as tmp:
        result, rows = match(names,decks,seed,Path(tmp)/"match",
                             checkpoint=path,headless=True,**opts)
    samples = []
    for row in rows:
        meta = row.pop("provenance")
        if meta["method"]=="forced" or (mixed and meta["seat"]!=seat):
            continue
        row["old_logp"] = meta["old_logp"]
        row["outcome"] = .5 if result["winner"] is None else float(meta["seat"]==result["winner"])
        samples.append(row)
    return samples


def ppo(model,catalog,args):
    model.eval()
    pool = DeckPool()
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-6)
    history = []
    path = args.checkpoint
    count = args.games or 16
    teachers = []
    if args.data:
        teachers,_,fresh = teacher_split(args.data,args.extra)
        teachers.extend(fresh)
    with ProcessPoolExecutor(4) as workers:
        for iteration in range((count+7)//8):
            weight = .1*max(0,1-iteration/max(1,(count-1)//8)) if teachers else 0
            jobs = [(19402+iteration*8+i,pool.pair(random),path) for i in range(min(8,count-iteration*8))]
            if getattr(args,'mixed',False):
                from agents.adapters import DECKS, EXPERT_DECKS
                presets = sorted(EXPERT_DECKS)
                for i,(seed,decks,current) in enumerate(jobs):
                    if getattr(args, "expert_heavy", False):
                        opponent = ('expert', 'expert', 'expert', 'rule',
                                    'dstcg', 'transformer')[i % 6]
                    else:
                        opponent = ('rule','dstcg','expert','transformer')[i//2]
                    if opponent=='expert':
                        decks = [DECKS[presets[iteration%len(presets)]]]*2
                    jobs[i] = (seed,decks,current,i%2,opponent,args.checkpoint)
            rows = sum(workers.map(rollout,jobs),[])
            random.shuffle(rows)
            data = []
            with torch.no_grad():
                for group in chunks(rows):
                    x = inputs(group,catalog)
                    scores,values,_ = model(**x)
                    act = torch.tensor([r["chosen"] for r in group],device="cuda")
                    old = values.new_tensor([r["old_logp"] for r in group])
                    target = values.new_tensor([r["outcome"] for r in group])
                    policy = torch.distributions.Categorical(logits=scores)
                    require((policy.log_prob(act)-old).abs().max().item()<.01,"behavior mismatch")
                    data.append((x,act,old,target,target-values.sigmoid()))
            for _ in range(2):
                random.shuffle(data)
                for x,act,old,target,adv in data:
                    scores,values,_ = model(**x)
                    policy = torch.distributions.Categorical(logits=scores)
                    ratio = (policy.log_prob(act)-old).exp()
                    gain = torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                    loss = -gain.mean()+.5*F.binary_cross_entropy_with_logits(values,target)-.01*policy.entropy().mean()
                    if weight:
                        demo = random.choices(teachers,k=16)
                        logits = model(**inputs(demo,catalog))[0]
                        labels = torch.tensor([r['chosen'] for r in demo],device=DEVICE)
                        loss = loss + weight*F.cross_entropy(logits,labels)
                    update(model,optimizer,loss)
            save(model,args.out)
            path = args.out/"best.pt"
            history.append(dict(imitation=weight,games=len(jobs),rows=len(rows),last_loss=loss.item()))
            (args.out/'progress.json').write_text(json.dumps(history),'utf8')
            print(history[-1],flush=True)
    return dict(history=history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["value","teacher","ppo"])
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--extra",type=Path,help="disjoint additional teacher archive for training only")
    parser.add_argument('--games',type=int)
    parser.add_argument('--mixed',action='store_true')
    parser.add_argument('--expert-heavy',action='store_true',
                        help='use expert as the primary mixed-PPO opponent')
    parser.add_argument('--head-only',action='store_true')
    parser.add_argument('--split-value',action='store_true')
    parser.add_argument('--freeze-layers',type=int,default=0,
                        help='freeze this many encoder layers from the input side')
    parser.add_argument('--value-weight',type=float,default=.5)
    parser.add_argument('--aux-weight',type=float,default=.1)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args = parser.parse_args()
    if args.split_value and (args.head_only or args.stage != "value"):
        parser.error("--split-value requires value training without --head-only")
    if (args.mixed and args.stage!='ppo') or (args.head_only and args.stage!='value'):
        parser.error('mixed requires ppo and head-only requires value')
    if args.games is not None and args.games < (2 if args.stage=='value' else 1):
        parser.error('insufficient games')
    if args.extra and (args.stage=="value" or not args.data):
        parser.error("--extra requires teacher data")
    if args.stage!="ppo" and not args.data:
        parser.error("--data required")
    args.out.mkdir(parents=True,exist_ok=False)
    global DEVICE
    DEVICE = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    model = Policy()
    model.restore(args.checkpoint)
    if args.split_value and model.critic is None:
        model.split_value()
    if args.head_only or args.split_value:
        model.requires_grad_(False)
        model.value.requires_grad_(True)
        if args.split_value:
            model.critic.requires_grad_(True)
            model.critic_norm.requires_grad_(True)
    if args.freeze_layers:
        if not 0 <= args.freeze_layers < len(model.encoder.layers):
            parser.error("--freeze-layers must be between 0 and the number of encoder layers - 1")
        for layer in model.encoder.layers[:args.freeze_layers]:
            layer.requires_grad_(False)
    model.to(DEVICE)
    catalog = Catalog()
    runner = ppo if args.stage=="ppo" else supervised
    metrics = runner(model,catalog,args)
    metrics.update(stage=args.stage,missing=sorted(catalog.missing))
    (args.out/"metrics.json").write_text(json.dumps(metrics,indent=2),"utf8")


if __name__=="__main__":
    main()
