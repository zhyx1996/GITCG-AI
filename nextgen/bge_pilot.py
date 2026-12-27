"""Independent GITCG text pilot. No writes to the active feature store."""
import argparse
from .bge_samples import partition, sources, sample, select_pairs
from hashlib import sha256
import json
from pathlib import Path
import random

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

from .catalog import ASSETS, CACHE73, WEIGHTS, definitions

# Explicit wording only. Predict a single unambiguous timing/target per group.
GROUPS = (("结束阶段", "行动阶段开始", "回合结束", "使用技能后", "受到伤害后"),
          ("我方出战角色", "对方出战角色", "所有我方角色", "所有敌方后台角色", "自身"))


def split(texts, old, ids):
    # Keep same titles, character skills and highly similar variants together.
    parent = list(range(len(ids)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen = {}
    for i,k in enumerate(ids):
        name = texts[i].split()[0]
        for key in (name, k//10 if 10000<=k<100000 else k):
            parent[root(i)] = root(seen.setdefault(key,i))
    for i,j in torch.triu((old@old.T)>.975,1).nonzero().tolist():
        parent[root(i)] = root(j)
    groups={k:[] for k in ("train","valid","test")}
    for i in range(len(ids)):
        groups[partition(ids[root(i)])].append(i)
    return groups


def triplets(z,y,reference):
    # For each known label choose the closest confusable negative by frozen cosine.
    same=y[:,None].eq(y[None,:])
    other=~same
    same.fill_diagonal_(False)
    has=same.any(1)&other.any(1)
    if not has.any():
        return z.sum()*0
    sims=reference@reference.T
    pos=sims.masked_fill(~same,-torch.inf).argmax(1)
    neg=sims.masked_fill(~other,-torch.inf).argmax(1)
    return F.relu(.08+(z*(z[neg]-z[pos])).sum(1))[has].mean()


def macro_f1(matrix):
    size=matrix.sum(0)+matrix.sum(1)
    return float((2*matrix.diag()/size.clamp_min(1))[size>0].mean()) if size.any() else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("games",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--limit",type=int,default=16384)
    p.add_argument("--supplement",type=Path,action="append",default=[])
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--frozen",action="store_true")
    p.add_argument("--compare",action="store_true")
    args=p.parse_args()
    if args.compare and (args.audit_only or args.frozen):
        p.error("compare runs all three arms")
    if args.limit<1:
        p.error("positive --limit required")
    torch.manual_seed(73)
    data=torch.load(CACHE73,map_location="cpu",weights_only=True)
    ids,old=data["ids"],data["vectors"]
    entries=definitions(ASSETS/"piovium-7.3.tar.gz")
    texts=[entries[i][0] for i in ids]
    groups=split(texts,old,ids)
    inputs=sources(args.games,args.limit,args.supplement,sha256(CACHE73.read_bytes()).hexdigest(),
                   sha256((ASSETS/"piovium-7.3.tar.gz").read_bytes()).hexdigest())
    banks,audit=sample(inputs,{ids[i]:k for k,v in groups.items() for i in v})
    if not all(banks.values()):
        raise ValueError("need games in all three partitions")
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"split.json").write_text(json.dumps({k:[ids[i] for i in v] for k,v in groups.items()}))
    (args.out/"coverage.json").write_text(json.dumps(audit,indent=2))
    print(audit["coverage"],flush=True)
    if args.audit_only:
        return
    for mode in (("frozen","last2","full") if args.compare else ("frozen" if args.frozen else "last2",)):
        out=args.out/mode if args.compare else args.out
        out.mkdir(exist_ok=True)
        print("Training",mode,flush=True)
        torch.manual_seed(73)
        train_arm(out,mode,random.Random(73),texts,groups,banks,ids,old,data)
        torch.cuda.empty_cache()


def train_arm(out,mode,rng,texts,groups,banks,ids,old,data):
    train=groups["train"]
    folder=ASSETS/"bge"
    assert sha256((folder/"model.safetensors").read_bytes()).hexdigest()==WEIGHTS
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModel.from_pretrained(folder,local_files_only=True).cuda().requires_grad_(False)
    tuned=model if mode=="full" else model.encoder.layer[-2:]
    tuned.requires_grad_(mode!="frozen")
    heads=nn.ModuleList([nn.Linear(512,len(g)) for g in GROUPS]).cuda()
    preview=nn.Sequential(nn.Linear(536,128),nn.SiLU(),nn.Linear(128,4)).cuda()
    opt=torch.optim.AdamW([dict(params=tuned.parameters(),lr=1e-5),
                           dict(params=list(heads.parameters())+list(preview.parameters()),lr=.001)])
    labels=[]
    for t in texts:
        row=[]
        for group in GROUPS:
            hits=[j for j,s in enumerate(group) if s in t]
            row.append(hits[0] if len(hits)==1 else -100)
        labels.append(row)
    labels=torch.tensor(labels,device="cuda")
    def encode(chunk):
        tokens=tok([texts[i] for i in chunk],padding=True,truncation=True,max_length=512,return_tensors="pt")
        return F.normalize(model(**tokens.to("cuda")).last_hidden_state[:,0],dim=-1)
    print("definitions",len(ids),{k:len(v) for k,v in groups.items()},flush=True)
    for epoch in range(4):
        for part in ((["train"] if epoch else [])+["valid"]+(["test"] if epoch==3 else [])):
            training=part=="train"
            bank=banks[part]
            matrices=[torch.zeros(len(g),len(g)) for g in GROUPS]
            vectors_eval=[]
            damage=damage_n=0
            model.train(training and mode!="frozen")
            order=groups[part].copy()
            if training:
                rng.shuffle(order)
            right=n=total=error=0
            with torch.set_grad_enabled(training):
                for start in range(0,len(order),16):
                    ix=order[start:start+16]
                    z=encode(ix)
                    if not training:
                        vectors_eval.append(z.cpu())
                    loss=2*(1-(z*old[ix].cuda()).sum(-1)).mean()
                    for j,head in enumerate(heads):
                        y=labels[ix,j]
                        mask=y>=0
                        if mask.any():
                            logits=head(z)[mask]
                            loss=loss+F.cross_entropy(logits,y[mask])
                            if training:
                                loss=loss+.2*triplets(z[mask],y[mask],old[ix].cuda()[mask])
                            size=len(GROUPS[j])
                            matrices[j]+=torch.bincount((y[mask]*size+logits.argmax(-1)).cpu(),
                                                       minlength=size*size).view(size,size)
                            n+=int(mask.sum())
                            right+=int((logits.argmax(-1)==y[mask]).sum())
                    pairs=list(select_pairs(bank,ids,ix,training,rng))
                    if pairs:
                        ctx,y=zip(*(pair for _,pair in pairs))
                        pred=preview(torch.cat([z[[j for j,_ in pairs]],z.new_tensor(ctx)],-1))
                        delta=F.smooth_l1_loss(pred,z.new_tensor(y))
                        actual=z.new_tensor(y)[:,0]
                        damage+=float((pred.detach()[:,0]-actual).abs()[actual>0].sum())
                        damage_n+=int((actual>0).sum())
                        loss=loss+delta
                        error+=delta.item()*len(pairs)
                        total+=len(pairs)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],1.,error_if_nonfinite=True)
                        opt.step()
            metrics=dict(epoch=epoch,part=part,right=right,count=n,
                         macro_f1=[macro_f1(m) for m in matrices],
                         preview_loss=error/total if total else None,preview_count=total,
                         damage_mae=damage/damage_n if damage_n else None,damage_count=damage_n)
            if not training:
                z=torch.cat(vectors_eval)
                metrics["recall_at_3"]=[]
                for y in labels[order].cpu().T:
                    x=z[y>=0]
                    y=y[y>=0]
                    sims=(x@x.T).fill_diagonal_(-torch.inf)
                    eligible=y[:,None].eq(y[None,:]).sum(1)>1
                    ranks=sims.topk(min(3,max(0,len(y)-1))).indices
                    hits=(y[ranks]==y[:,None]).any(1)
                    metrics["recall_at_3"].append(float(hits[eligible].float().mean()) if eligible.any() else None)
            print(metrics,flush=True)
            with (out/"metrics.jsonl").open("a",encoding="utf8") as stream:
                print(json.dumps(metrics,allow_nan=False),file=stream)
    if mode=="frozen":
        return
    model.eval().requires_grad_(False)
    vectors=torch.cat([encode(list(range(i,min(i+16,len(ids))))).cpu() for i in range(0,len(ids),16)])
    u,_,vh=torch.linalg.svd(vectors[train].T@old[train],full_matrices=False)
    aligned=vectors@(u@vh)
    model.save_pretrained(out/"encoder",safe_serialization=True)
    digest=sha256((out/"encoder/model.safetensors").read_bytes()).hexdigest()
    torch.save(dict(data,vectors=aligned,encoder="gitcg-bge-"+digest,rotation=u@vh),out/"pilot.pt")
    print("complete",digest,"heldout cosine",(aligned[groups["test"]]*old[groups["test"]]).sum(-1).mean().item(),flush=True)


if __name__=="__main__":
    main()
