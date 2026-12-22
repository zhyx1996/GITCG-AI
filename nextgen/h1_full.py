"""Bounded-memory H1 training and fresh paired evaluation."""
import json
import os
import random
import time
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
from .h1_expand import ROOT, PILOT, SEED, write_json, DeckPool
from .h1_pack import pack
from .h1_train import load, epoch, Catalog, Policy, PreviewHead, INIT, save_model
from .ppo_suite import eval_play, evaluation_jobs

CONFIG = dict(kl_weight=1., positives=(5,8,6,4))


def blocks(split):
    games = json.loads((ROOT/"games.json").read_bytes())
    assert len(games)==10000
    ids = []
    for i in range(1000):
        chunk = games[10*i:10*i+10]
        assert len({g["split"] for g in chunk})==1
        if chunk[0]["split"]==split:
            ids.append(i)
    assert len(ids)==(800 if split=="train" else 100)
    return ids


def batches(ids, iteration):
    rng = random.Random(SEED+iteration)
    ids = ids.copy()
    rng.shuffle(ids)
    for start in range(0,len(ids),10):
        group = load(ids[start:start+10],ROOT)
        rng.shuffle(group)
        yield from group
        if start%100==90:
            print("epoch",iteration,"blocks",start+10,flush=True)


def train():
    torch.manual_seed(SEED)
    base,model = Policy(),Policy()
    for m in (base,model):
        m.restore(INIT)
        m.cuda().eval()
    base.requires_grad_(False)
    head = PreviewHead().cuda()
    cards = Catalog().features.cuda()
    opt = torch.optim.AdamW([dict(params=model.parameters(),lr=2e-6),
                             dict(params=head.parameters(),lr=5e-4)],weight_decay=.01)
    train_ids = blocks("train")
    val = load(blocks("validation"),ROOT)
    info = dict(config=CONFIG,init=str(INIT),sha256=sha256(INIT.read_bytes()).hexdigest(),epochs=[])
    resume = ROOT/"resume.pt"
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        assert state["info"]["sha256"]==info["sha256"] and state["info"]["config"]==CONFIG
        info = state["info"]
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
    else:
        info["initial"] = epoch(val,cards,base,model,head,**CONFIG)
    for i in range(len(info["epochs"])+1,5):
        t = epoch(batches(train_ids,i),cards,base,model,head,opt,**CONFIG)
        a = epoch(val,cards,base,model,head,**CONFIG)
        info["epochs"].append(dict(train=t,validation=a))
        score = a["preview_loss"]+a["kl"]+a["value_mse"]
        save_model(model,ROOT/"last.pt")
        save_model(head,ROOT/"last-head.pt")
        if score<info.get("score",float("inf")):
            info.update(score=score,best_epoch=i)
            save_model(model,ROOT/"best.pt")
            save_model(head,ROOT/"best-head.pt")
        tmp = resume.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(),head=head.state_dict(),opt=opt.state_dict(),info=info),tmp)
        tmp.replace(resume)
        write_json(ROOT/"metrics.json",info)
        print("validation",i,a,flush=True)
    model.restore(ROOT/"best.pt")
    head.load_state_dict(torch.load(ROOT/"best-head.pt",weights_only=True))
    test = load(blocks("test"),ROOT)
    info["test"] = epoch(test,cards,base,model,head,**CONFIG)
    model.restore(PILOT/"best.pt")
    head.load_state_dict(torch.load(PILOT/"best-head.pt",weights_only=True))
    info["pilot_test"] = epoch(test,cards,base,model,head,**CONFIG)
    write_json(ROOT/"metrics.json",info)


def evaluate():
    os.environ["GI_TCG_INFERENCE_DEVICE"]="cuda"
    summary = {}
    with ProcessPoolExecutor(4) as pool:
        for name,cp in (("control",INIT),("pilot",PILOT/"best.pt"),("best",ROOT/"best.pt")):
            digest = sha256(cp.read_bytes()).hexdigest()
            folder = ROOT/(name+"-"+digest[:16])
            folder.mkdir(exist_ok=True)
            jobs = evaluation_jobs(DeckPool(),str(cp),1,50,True,base=17815231)
            paths = [folder/f"{i}.json" for i in range(len(jobs))]
            pending = {pool.submit(eval_play,j):p for j,p in zip(jobs,paths) if not p.exists()}
            for k,f in enumerate(as_completed(pending),1):
                result = f.result()
                if result.get("engine_error"):
                    raise RuntimeError(result)
                write_json(pending[f],result)
                if k%12==0:
                    print(name,k,len(pending),flush=True)
            games = [json.loads(p.read_bytes()) for p in paths]
            assert len(games)==312
            summary[name] = dict(hash=digest,games=games,wins=sum(r["won"] for r in games))
            write_json(ROOT/"evaluation.json",summary)
    for group in zip(*(r["games"] for r in summary.values()),strict=True):
        assert len({(r["seed"],r["seat"],r["opponent"],tuple(r["decks"])) for r in group})==1
    print("complete",{k:v["wins"] for k,v in summary.items()},flush=True)


def main():
    torch.set_num_threads(2)
    catalog = Catalog()
    for i in range(1000):
        pack(i,catalog,ROOT)
        if i%10==9:
            print("packed",i+1,flush=True)
    while not (ROOT/"games.json").exists():
        time.sleep(3)
    if not (ROOT/"metrics.json").exists() or "test" not in json.loads((ROOT/"metrics.json").read_bytes()):
        train()
        torch.cuda.empty_cache()
    evaluate()


if __name__=="__main__":
    main()
