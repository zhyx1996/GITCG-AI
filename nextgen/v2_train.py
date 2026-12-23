"""V2 supervised warm start. Run with python -m nextgen.v2_train."""
import json, random, zlib, time, hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import torch
from torch.nn import functional as F
from .ledger_policy import LedgerPolicy
from .ledger import ledger_batch, legacy_snapshot
from .features import batch
from .policy import Policy
from .catalog import Catalog
from .preview import SLOTS
from .offline import mcp_examples
from .h1_full import blocks, ROOT
from agents.adapters import DECKS
from arena.pool import DATA

OUT = Path('runs/v2-joint-01')
INIT = Path('runs/v2-ledger/initial.pt')
DSH = Path('runs/training-material/mcp-dsh-6022-6041-6050-6070')
SEED = 572901


def save(obj, path):
    temp = path.with_suffix('.tmp')
    torch.save(obj,temp)
    temp.replace(path)


def setup():
    global catalog, games, decks
    torch.set_num_threads(1)
    catalog = Catalog()
    games = json.loads((ROOT/'games.json').read_bytes())
    decks = {d['id']:d for d in map(json.loads, DATA.read_bytes().splitlines())}
    decks.update(DECKS)


def enrich(row, deck):
    if 'card_ledger' in row:
        return
    state = legacy_snapshot(row)
    counts = Counter(decks[deck]['cards'])
    assert sum(counts.values()) == 30
    for item in state['cards']:
        if item[0] == 0:
            item[2] = counts.pop(item[1],0)
    state['cards'].extend([0,key,n,0,0,0] for key,n in counts.items())
    state['known'][0] = True
    row['card_ledger'] = state


def pack(i):
    path = OUT/f'pack-{i}.pt'
    if path.exists():
        return path
    rows = []
    for j in range(i*10,i*10+10):
        game = games[j]
        for r in json.loads(zlib.decompress((ROOT/f'{j}.z').read_bytes())):
            meta = r['provenance']
            s = meta['seat']
            assert game['agents'][s] == meta['agent']
            enrich(r,game['decks'][s])
            r['outcome'] = .5 if game['winner'] is None else float(s==game['winner'])
            rows.append(r)
    random.Random(SEED+i).shuffle(rows)
    groups = []
    for start in range(0,len(rows),64):
        rs = rows[start:start+64]
        x = ledger_batch(rs,catalog,indexed=True)
        old = batch(rs,catalog,indexed=True)
        for key in ('act','act_keep','targets','move_card'):
            assert torch.equal(x[key],old[key])
        slots,idx,y,bc = [],[],[],[]
        for b,r in enumerate(rs):
            refs = {e['ref']:k for k,e in enumerate(r['entities'],1)}
            slots.append([refs[key] for key in SLOTS])
            m = r['provenance']
            teach = m['agent']=='expert' and m['method'].startswith('deck/') and len(r['legal_actions'])>1
            bc.append(r['chosen'] if teach else -100)
            assert len(r['preview_v1']) == len(r['legal_actions'])
            for a,t in enumerate(r['preview_v1']):
                if t is not None:
                    idx.append((b,a))
                    y.append(t)
        groups.append((x,old,torch.tensor(slots),torch.tensor(idx),torch.tensor(y,dtype=torch.float),
                       torch.tensor(bc),torch.tensor([r['outcome'] for r in rs])))
    save(groups,path)
    return path


def expand(x,cards):
    return {k:cards[v.cuda().squeeze(-1).long()] if k in ('entity_card','move_card','ledger_card','opp_card','hist_cards') else v.cuda() for k,v in x.items()}


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def main():
    OUT.mkdir(exist_ok=True)
    setup()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model = LedgerPolicy()
    model.load_state_dict(load(INIT))
    model.cuda()
    teacher = Policy()
    teacher.restore(ROOT/'best.pt')
    teacher.cuda().eval().requires_grad_(False)
    cards = catalog.features.cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True)
    examples = [r for split,_,pairs in mcp_examples(DSH) if split=='train' for r,_ in pairs
                if r['outcome']==1 and len(r['legal_actions'])>1]
    assert len(examples)==411
    rng = random.Random(SEED)
    rng.shuffle(examples)
    extra = [(ledger_batch(examples[i:i+32],catalog),torch.tensor([r['chosen'] for r in examples[i:i+32]])) for i in range(0,len(examples),32)]
    print(torch.cuda.get_device_name(), 'DSH',len(examples),flush=True)
    train,valid = blocks('train'),blocks('validation')
    rng.shuffle(train)
    paths = [INIT,ROOT/'best.pt',ROOT/'games.json',DSH/'candidates.jsonl',Path(__file__),Path('nextgen/ledger.py'),Path('nextgen/features.py')]
    signature = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    stamp = OUT/'sources.json'
    if stamp.exists() and json.loads(stamp.read_bytes())!=signature:
        raise ValueError('source changed, use a fresh output directory')
    stamp.write_text(json.dumps(signature))
    step,first,best = 0,0,float('inf')
    resume = OUT/'resume.pt'
    if resume.exists():
        state = load(resume)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        first,step,best = state['epoch'],state['step'],state['best']
    start = time.time()
    with ProcessPoolExecutor(4,initializer=setup) as pool:
        jobs = {i:pool.submit(pack,i) for i in train+valid}
        for epoch in range(first,4):
            for training,ids in [(True,train),(False,valid)]:
                model.train(training)
                order = ids.copy()
                shuffle = random.Random(SEED+epoch)
                if training and epoch:
                    shuffle.shuffle(order)
                totals = torch.zeros(8,device='cuda',dtype=torch.float64)
                for n,i in enumerate(order,1):
                    path = jobs[i].result()
                    groups = load(path)
                    if training and isinstance(groups[0][1],dict):
                        with torch.no_grad():
                            for k,(x,old,*rest) in enumerate(groups):
                                prob = teacher(**expand(old,cards))[0].float().softmax(-1)
                                assert torch.isfinite(prob).all()
                                groups[k] = (x,prob.cpu(),*rest)
                        save(groups,path)
                    if training:
                        shuffle.shuffle(groups)
                    for x,p,slots,idx,y,bc,v in groups:
                        x = expand(x,cards)
                        b,a = idx.cuda().unbind(1)
                        y,bc,v = y.cuda(),bc.cuda(),v.cuda()
                        with torch.set_grad_enabled(training),torch.autocast('cuda',dtype=torch.bfloat16):
                            (scores,value,_),actions,tokens = model(**x,return_tokens=True)
                            pred = model.feedback.head(actions,tokens,slots.cuda())[b,a].float()
                            num = F.smooth_l1_loss(pred[...,:3],y[...,:3],reduction='none')
                            preview = (num*(1+4*y[...,:3].ne(0))).mean()+F.binary_cross_entropy_with_logits(pred[...,3:],y[...,3:],pos_weight=y.new_tensor([5,8,6,4]))
                            scores = scores.float().masked_fill(~x['act_keep'],-1e8)
                            count = bc.ne(-100).sum()
                            ce = F.cross_entropy(scores,bc,reduction='sum')
                            val = F.binary_cross_entropy_with_logits(value.float(),v)
                            loss = ce/count.clamp_min(1)+preview+.25*val
                            if training:
                                progress = (epoch+(n-1)/800)/4
                                weight = .2*max(0,1-progress/.75)
                                if weight:
                                    loss = loss+weight*F.kl_div(scores.log_softmax(-1),p.cuda(),reduction='batchmean')
                                if step%16==0:
                                    d,t = extra[(step//16)%len(extra)]
                                    loss = loss+.1*F.cross_entropy(model(**{k:q.cuda() for k,q in d.items()})[0].float(),t.cuda())
                                opt.param_groups[0]['lr'] = 2e-4*min(1,(step+1)/300)*(1-.9*progress)
                                opt.zero_grad(set_to_none=True)
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                                opt.step()
                                step += 1
                        with torch.no_grad():
                            totals += torch.stack([ce,count,(scores.argmax(1)==bc).sum(),preview*len(y),v.new_tensor(len(y)),val*len(v),v.new_tensor(len(v)),loss])
                    if n in (1,5) or n%20==0:
                        c,m,h,q,l,w,r,z = totals.tolist()
                        assert torch.isfinite(totals).all()
                        metric = c/max(m,1)+q/l+.25*w/r
                        print(json.dumps(dict(epoch=epoch+1,train=training,blocks=n,step=step,rows=r,labels=l,expert=m,hit=h/max(m,1),ce=c/max(m,1),preview=q/l,value=w/r,metric=metric,seconds=round(time.time()-start))),flush=True)
                if training:
                    save(model.state_dict(),OUT/'last.pt')
                else:
                    if metric<best:
                        best = metric
                        save(model.state_dict(),OUT/'best.pt')
                    save(dict(model=model.state_dict(),opt=opt.state_dict(),epoch=epoch+1,step=step,best=best),resume)
    print('complete',flush=True)

if __name__=='__main__':
    main()
