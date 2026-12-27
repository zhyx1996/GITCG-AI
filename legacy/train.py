"""Offline policy imitation + terminal-value baseline, not a self-play/PPO runner."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .policy import Config, EntityPolicy, SCHEMA_VERSION, collect_vocab, collate

def read_rows(path):
    with open(path,encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]

def loss_for(model, rows, vocab, device='cpu'):
    batch = collate(rows,vocab,device)
    for x in rows:
        if type(x['chosen']) is not int or not 0 <= x['chosen'] < len(x['legal_actions']):
            raise ValueError('chosen 必须是合法动作列表的有效索引')
        if x['outcome'] not in (0.,0.5,1.):
            raise ValueError('outcome 必须是本方视角的 0 / 0.5 / 1')
    labels = torch.tensor([x['chosen'] for x in rows],device=device)
    outcomes = torch.tensor([x['outcome'] for x in rows],device=device,dtype=torch.float32)
    logits, values = model(**batch)
    return F.cross_entropy(logits,labels) + .5*F.binary_cross_entropy_with_logits(values,outcomes)

def load_model(path, device='cpu'):
    data = torch.load(path,map_location=device,weights_only=True)
    if data['schema'] != SCHEMA_VERSION:
        raise ValueError('checkpoint 特征版本不兼容')
    model = EntityPolicy(Config(**data['config'])).to(device)
    model.load_state_dict(data['state_dict'])
    return model.eval(),data['vocab']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--out', type=Path, default=Path('gi_policy.pt'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if min(args.epochs,args.batch_size)<1:
        p.error('epochs 和 batch size 必须为正整数')
    rows=read_rows(args.data)
    if not rows:
        p.error('数据为空')
    torch.manual_seed(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(1)
    rng=random.Random(args.seed)
    vocab=collect_vocab(rows)
    cfg=Config(len(vocab)+2)
    model=EntityPolicy(cfg).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        weighted=0.
        for i in range(0,len(rows),args.batch_size):
            batch=rows[i:i+args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss=loss_for(model,batch,vocab,args.device)
            loss.backward()
            nn_clip = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(nn_clip).item():
                raise RuntimeError('非有限梯度，未保存权重')
            opt.step()
            weighted+=loss.item()*len(batch)
        print(f'epoch={epoch+1} train_loss={weighted/len(rows):.4f}')
    torch.save({'schema':SCHEMA_VERSION,'config':asdict(cfg),'vocab':vocab,
                'state_dict':model.state_dict()}, args.out)
    print(f'saved {args.out}')

if __name__ == '__main__':
    main()
