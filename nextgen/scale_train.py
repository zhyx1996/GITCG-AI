"""GPU ablation: dataset size and DSTCG policy loss, with identical initialization."""
from collections import Counter
import json
import random
import time

import torch
from .scale_cache import CACHE, ROOT, INIT, DATA
from .catalog import Catalog
from .policy import Policy
from .ppo_suite import require, write_json
from .train_gpu import epoch

WEIGHTS = {"B":1.0, "C":1.0, "D":.5, "E":0.0}
GROUPS = {"train":range(200),"validation":range(200,225),"test":range(225,250)}


def load():
    groups = []
    for i in range(250):
        packed = torch.load(CACHE/f"{i}.pt",map_location="cpu",weights_only=True)
        for x,labels in packed:
            for row in labels:
                row["legal_actions"] = range(row.pop("size"))
        groups.append(packed)
        if (i+1)%25==0:
            print("loaded",i+1,flush=True)
    return groups


def select(groups, ids, weight):
    result = []
    for i in ids:
        for x,rows in groups[i]:
            y = [dict(r,imitation_weight=weight if r["teacher_agent"]=="dstcg" else 1.)
                 for r in rows]
            result.append((x,y))
    return result


def evaluate(model, test, cards):
    metrics = epoch(model,test,cards)
    for agent in ("expert","dstcg"):
        subset = []
        for x, rows in test:
            ids = [j for j,r in enumerate(rows) if r["teacher_agent"]==agent]
            if ids:
                subset.append(({k:v[ids] for k,v in x.items()},[rows[j] for j in ids]))
        metrics[agent] = epoch(model,subset,cards)
    return metrics


def save(obj,path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def fit(label,groups,cards):
    folder = ROOT/label
    folder.mkdir(exist_ok=True)
    checkpoint = folder/"best.pt"
    resume = folder/"resume.pt"
    report = folder/"metrics.json"
    if report.exists() and "test" in json.loads(report.read_text()):
        return
    torch.manual_seed(INIT)
    model = Policy().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
    weight = WEIGHTS[label]
    train = select(groups,range(80) if label=="B" else GROUPS["train"],weight)
    val = select(groups,range(200,210) if label=="B" else GROUPS["validation"],weight)
    info = dict(label=label,seed=INIT,dstcg_weight=weight,
                train_counts=dict(Counter(r["teacher_agent"] for _,rows in train for r in rows)),
                validation_rows=sum(len(y) for _,y in val),best_epoch=0,epochs=[])
    if resume.exists():
        saved = torch.load(resume,weights_only=True,map_location="cpu")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        info = saved["info"]
        save(saved["best"],checkpoint)
        del saved
    print(label,info["train_counts"],"resume",len(info["epochs"]),flush=True)
    for step in range(len(info["epochs"])+1,11):
        if step-1-info["best_epoch"]>=3:
            break
        order = train.copy()
        random.Random(INIT+step).shuffle(order)
        since = time.monotonic()
        metrics = Counter()
        count = 0
        for start in range(0,len(order),250):
            part = order[start:start+250]
            m = epoch(model,part,cards,optimizer)
            n = sum(len(y) for _,y in part)
            metrics.update({k:v*n for k,v in m.items()})
            count += n
            print(label,step,start+len(part),len(order),round(time.monotonic()-since,1),flush=True)
        stats = epoch(model,val,cards)
        info["epochs"].append(dict(train={k:v/count for k,v in metrics.items()},validation=stats))
        if info["best_epoch"]==0 or stats["nll"] < info["epochs"][info["best_epoch"]-1]["validation"]["nll"]:
            info["best_epoch"] = step
            best = {k:v.cpu() for k,v in model.state_dict().items()}
        else:
            best = torch.load(checkpoint,weights_only=True,map_location="cpu")
        save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),info=info,
                  cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),best=best),resume)
        save(best,checkpoint)
        write_json(report,info)
        print(label,"epoch",step,stats,"best",info["best_epoch"],flush=True)
    model.restore(checkpoint)
    info["test"] = evaluate(model,select(groups,GROUPS["test"],1.),cards)
    write_json(report,info)
    print(label,"test",info["test"],flush=True)


def main():
    require(torch.cuda.is_available(),"GPU required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    games = json.loads((DATA/"games.json").read_text())["games"]
    require(len(games)==5000 and len({g["decks"][1] for g in games[::2]})==2500,"deck count")
    for split,ids in GROUPS.items():
        require(all(games[i*20+k]["split"]==split for i in ids for k in range(20)),"bad split")
    cards = Catalog().features.cuda()
    groups = load()
    for label in WEIGHTS:
        fit(label,groups,cards)
    model = Policy().cuda()
    model.restore("runs/gpu500/best.pt")
    baseline = evaluate(model,select(groups,GROUPS["test"],1.),cards)
    write_json(ROOT/"A.json",baseline)
    print("gpu500 test",baseline,flush=True)


if __name__=="__main__":
    main()
