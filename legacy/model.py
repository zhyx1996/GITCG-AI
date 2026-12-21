"""Entity Transformer for player-view Genius Invokation observations."""
from dataclasses import dataclass
from math import isfinite
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

SCHEMA_VERSION = 1
ELEMENTS = ('cryo', 'hydro', 'pyro', 'electro', 'anemo', 'geo', 'dendro', 'omni')
KINDS = ('global', 'team', 'character', 'hand_card', 'support', 'summon',
         'status', 'equipment', 'visible_choice')
VERBS = ('play_card', 'use_skill', 'switch', 'end_round', 'tune',
         'mulligan', 'reroll', 'choose_active', 'choose_option', 'confirm', 'pass')
SIDES = ('neutral', 'self', 'opponent')
PHASES = ('mulligan', 'choose_active', 'roll', 'action', 'end', 'forced_switch', 'choice')
EF = ('round','own_turn','opp_ended_round','hand_count','deck_count','dice_count',
      'on_dice','off_dice','switch_is_fast','can_switch','can_play','can_skill',
      'status_count','summon_count','support_count','hp','max_hp','energy','max_energy',
      'active','alive','aura_count','equipment_count','uses','stacks','cost','slot',
      'cost_reduction','shield') + tuple('dice_' + e for e in ELEMENTS) + tuple('aura_' + e for e in ELEMENTS[:-1])
AF = ('dice_cost','same_cost','any_cost','energy_cost','fast','elemental_cost',
      'payment_count','choice_count') + tuple('payment_' + e for e in ELEMENTS)

def enum(value, options, field, optional=False):
    if value is None and optional:
        return 0
    if value not in options:
        raise ValueError(f'{field}: 未知类别 {value!r}')
    return options.index(value) + 1

def numeric(row, fields):
    f = row.get('features', {})
    unknown = f.keys() - set(fields)
    if unknown:
        raise ValueError(f'未知特征: {sorted(unknown)}')
    values, known = [], []
    for key in fields:
        value = f.get(key)
        if value is not None and (not isinstance(value, (int, float)) or not isfinite(value)):
            raise ValueError(f'{key}: 特征应为有限数值或 null')
        values.append(float(value) if value is not None else 0.)
        known.append(float(value is not None))
    return values + known

def collect_vocab(rows):
    """Run on training rows only; serialize the returned vocabulary with the model."""
    ids = {'card:' + str(e['card_id']) for row in rows for e in row['entities'] if e.get('card_id') is not None}
    ids.update('action:' + str(a['action_id']) for row in rows for a in row['legal_actions'] if a.get('action_id') is not None)
    return {cid: i + 2 for i, cid in enumerate(sorted(ids))}

def collate(rows, vocab, device=None, *, state_only=False):
    """Build a batch from already-redacted simulator player views, not raw game state."""
    if not rows:
        raise ValueError('batch 不能为空')
    B = len(rows)
    E = max(len(x['entities']) + 1 for x in rows)
    A = max(len(x['legal_actions']) for x in rows)
    if not A and not state_only:
        raise ValueError('只编码需要决策的局面')
    enc = torch.zeros(B,E,5,dtype=torch.long)
    enc_num = torch.zeros(B,E,2*len(EF))
    enc_keep = torch.zeros(B,E,dtype=torch.bool)
    act = torch.zeros(B,A,5,dtype=torch.long)
    act_num = torch.zeros(B,A,2*len(AF))
    act_keep = torch.zeros(B,A,dtype=torch.bool)
    for b, row in enumerate(rows):
        phase = enum(row['phase'], PHASES, 'phase')
        actions = row['legal_actions']
        if not actions and not state_only:
            raise ValueError('不可混入无动作的终局')
        enc[b,0] = torch.tensor([enum('global', KINDS,'kind'), 0, 0, 0, phase])
        enc_num[b,0] = torch.tensor(numeric({'features': row.get('global', {})}, EF))
        enc_keep[b,0] = True
        refs = {}
        for i, x in enumerate(row['entities'], 1):
            kind, side, ref = x['kind'], x['side'], x['ref']
            if not isinstance(ref, str) or not ref or ref in refs or kind == 'global':
                raise ValueError(f'无效或重复的实体引用: {ref!r}')
            if side == 'opponent' and kind in ('hand_card','visible_choice'):
                raise ValueError('不允许传入对手隐藏手牌或备选项；只用公开计数')
            if side == 'opponent' and any(k in {'dice_' + e for e in ELEMENTS} or k in
                  ('on_dice','off_dice') for k in x.get('features', {})):
                raise ValueError('不允许用对手隐藏骰子构成')
            refs[ref] = i
            cid = x.get('card_id')
            enc[b,i] = torch.tensor([enum(kind,KINDS,'kind'), enum(side,SIDES,'side'),
                enum(x.get('element'),ELEMENTS,'element',True),
                vocab.get('card:' + str(cid), 1) if cid is not None else 0, phase])
            enc_num[b,i] = torch.tensor(numeric(x, EF))
            enc_keep[b,i] = True
        for j, x in enumerate(actions):
            source,target = x.get('source'), x.get('target')
            for ref in (source,target):
                if ref is not None and ref not in refs:
                    raise ValueError(f'动作引用了不存在或不可见的实体: {ref!r}')
            act[b,j] = torch.tensor([enum(x['verb'],VERBS,'verb'),
                refs.get(source,0), refs.get(target,0),
                enum(x.get('element'),ELEMENTS,'element',True),
                vocab.get('action:' + str(x['action_id']),1) if x.get('action_id') is not None else 0])
            act_num[b,j] = torch.tensor(numeric(x, AF))
            act_keep[b,j] = True
    out = {'enc':enc,'enc_num':enc_num,'enc_keep':enc_keep,
           'act':act,'act_num':act_num,'act_keep':act_keep}
    return {k:v.to(device) for k,v in out.items()} if device is not None else out

@dataclass(frozen=True)
class Config:
    vocab_size: int
    width: int = 128
    layers: int = 3
    heads: int = 4
    dropout: float = 0.0

class EntityPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.vocab_size < 2 or cfg.width <= 0 or cfg.heads <= 0 or cfg.layers <= 0 or cfg.width % cfg.heads:
            raise ValueError('需要 vocab_size>=2，且 width 能被 heads 整除')
        self.cfg = cfg
        d = cfg.width
        self.kind = nn.Embedding(len(KINDS)+1,d,padding_idx=0)
        self.side = nn.Embedding(len(SIDES)+1,d,padding_idx=0)
        self.element = nn.Embedding(len(ELEMENTS)+1,d,padding_idx=0)
        self.card = nn.Embedding(cfg.vocab_size,d,padding_idx=0)
        self.phase = nn.Embedding(len(PHASES)+1,d,padding_idx=0)
        self.verb = nn.Embedding(len(VERBS)+1,d,padding_idx=0)
        self.numbers = nn.Linear(2*len(EF), d)
        self.action_numbers = nn.Linear(2*len(AF), d)
        layer = nn.TransformerEncoderLayer(d,cfg.heads,4*d,cfg.dropout,
                                           activation='gelu',batch_first=True,norm_first=True)
        self.encoder = nn.TransformerEncoder(layer,cfg.layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.policy = nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,1))
        self.value = nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))

    @staticmethod
    def scale(x):
        return torch.sign(x) * torch.log1p(x.abs())

    def forward(self, enc, enc_num, enc_keep, act, act_num, act_keep):
        kind,side,elem,card,phase = enc.unbind(-1)
        x = self.kind(kind)+self.side(side)+self.element(elem)+self.card(card)+self.phase(phase)
        x = self.encoder(x+self.numbers(self.scale(enc_num)),src_key_padding_mask=~enc_keep)
        g = x[:,0]
        verb,source,target,e,aid = act.unbind(-1)
        def gather(index):
            return x.gather(1,index[...,None].expand(-1,-1,x.shape[-1]))
        a = self.verb(verb)+self.element(e)+self.card(aid)+self.action_numbers(self.scale(act_num))
        logits = self.policy(torch.cat((g[:,None].expand_as(a),gather(source),gather(target),a),-1)).squeeze(-1)
        logits = logits.masked_fill(~act_keep,-torch.inf)
        return logits,self.value(g).squeeze(-1)

    @torch.no_grad()
    def choose(self, batch, greedy=False):
        logits,value_logits = self(**batch)
        idx = logits.argmax(-1) if greedy else Categorical(logits=logits).sample()
        return idx,logits.softmax(-1),value_logits.sigmoid()
