"""H1 pilot. Train preview predictions with a frozen G2 policy as anchor."""
from pathlib import Path
import random
from hashlib import sha256
import torch
import torch.nn.functional as F
from .h1_data import ROOT, SEED
from .ppo_suite import Policy, Catalog, write_json, save_model
from .preview import PreviewHead, FIELDS

INIT = Path("runs/ppo-g-v1/G2/last.pt")


def load(ids, root=ROOT):
    return [g for i in ids for g in torch.load(root/f"block-{i}.pt",weights_only=True)]


def epoch(groups, cards, base, model, head, opt=None, *, kl_weight=2., positives=(12,8,16,4)):
    # Keep dropout off for deterministic comparison with the frozen reference.
    model.eval()
    head.train(opt is not None)
    stats = torch.zeros(6,device="cuda",dtype=torch.float64)
    counts = torch.zeros(4,7,device="cuda",dtype=torch.float64)
    weights = cards.new_tensor(positives)
    for x,slots,idx,y in groups:
        x = {k:v.cuda() for k,v in x.items()}
        for key in ("entity_card","move_card","hist_cards","opp_card"):
            x[key] = cards[x[key].squeeze(-1).long()]
        b,j = idx.cuda().unbind(1)
        y = y.cuda()
        with torch.no_grad():
            prior, v0, _ = base(**x)
            prior = prior.masked_fill(~x["act_keep"],-1e8)
        with torch.set_grad_enabled(opt is not None):
            (scores,v,_),actions,tokens = model(**x,return_tokens=True)
            pred = head(actions,tokens,slots.cuda())[b,j]
            scores = scores.masked_fill(~x["act_keep"],-1e8)
            kl = F.kl_div(scores.log_softmax(-1),prior.softmax(-1),reduction="batchmean")
            reg = F.smooth_l1_loss(pred[...,:3],y[...,:3],reduction="none")
            num = (reg*(1+4*y[...,:3].ne(0))).mean()
            binary = F.binary_cross_entropy_with_logits(pred[...,3:],y[...,3:],pos_weight=weights)
            value = F.mse_loss(v.sigmoid(),v0.sigmoid())
            loss = num+binary+kl_weight*kl+value
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],1.,error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            n = len(y)
            stats += torch.stack(((num+binary)*n,kl*len(scores),
                (prior.argmax(-1)!=scores.argmax(-1)).sum(),value*len(scores),
                scores.new_tensor(n),scores.new_tensor(len(scores))))
            mask = y.ne(0)
            hit = pred.gt(0)
            counts[0] += mask.sum((0,1))
            counts[1] += ((pred-y).abs()*mask).sum((0,1))
            counts[2] += (hit&mask).sum((0,1))
            counts[3] += hit.sum((0,1))
    aux,kl,changed,mse,n,r = stats.tolist()
    result = dict(rows=int(r),moves=int(n),preview_loss=aux/n,kl=kl/r,changed=changed/r,value_mse=mse/r)
    for i,(pos,err,tp,det) in enumerate(counts.T.tolist()):
        result[FIELDS[i]] = dict(positive=int(pos), **(
            dict(nonzero_mae=err/max(pos,1)) if i<3 else
            dict(precision=tp/max(det,1),recall=tp/max(pos,1))))
    return result


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    base,model = Policy(),Policy()
    for m in (base,model):
        m.restore(INIT)
        m.cuda().eval()
    base.requires_grad_(False)
    head = PreviewHead().cuda()
    cards = Catalog().features.cuda()
    opt = torch.optim.AdamW([dict(params=model.parameters(),lr=2e-6),
                             dict(params=head.parameters(),lr=5e-4)],weight_decay=.01)
    train,val = load(range(80)),load(range(80,90))
    info = dict(init=str(INIT),sha256=sha256(INIT.read_bytes()).hexdigest(),epochs=[])
    info["initial"] = epoch(val,cards,base,model,head)
    best = float("inf")
    for i in range(1,5):
        random.Random(SEED+i).shuffle(train)
        t = epoch(train,cards,base,model,head,opt)
        a = epoch(val,cards,base,model,head)
        info["epochs"].append(dict(train=t,validation=a))
        score = a["preview_loss"]+2*a["kl"]+a["value_mse"]
        save_model(model,ROOT/"last.pt")
        save_model(head,ROOT/"last-head.pt")
        if score<best:
            best = score
            info["best_epoch"] = i
            save_model(model,ROOT/"best.pt")
            save_model(head,ROOT/"best-head.pt")
        write_json(ROOT/"metrics.json",info)
        print(i,a,flush=True)
    model.restore(ROOT/"best.pt")
    head.load_state_dict(torch.load(ROOT/"best-head.pt",weights_only=True))
    info["test"] = epoch(load(range(90,100)),cards,base,model,head)
    write_json(ROOT/"metrics.json",info)
    print("test",info["test"])


if __name__=="__main__":
    main()
