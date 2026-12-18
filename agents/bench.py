"""Interpret the observed GITCG-Bench d2 general.r1 grammar, not arbitrary code."""
from collections import Counter
import json
import operator
from .adapters import DATA, board, key, vectors

OPS={'==':operator.eq,'!=':operator.ne,'>=':operator.ge,'<=':operator.le,'<':operator.lt,'>':operator.gt}

def tag(k):
    return {321:'place',322:'ally',312:'artifact'}.get(k//1000)

class Bench:
    def __init__(self):
        self.plan=json.loads((DATA/'plan.json').read_bytes())
        if self.plan['planId']!='d1e9283f90bb':raise ValueError('wrong plan revision')
        self.opening=self.plan['opening']

    def choose(self,row):
        s=board(row)
        state,acts=vectors(row,s)
        hand=Counter(h['id'] for h in s['hand'])
        refs={e['ref']:e for e in row['entities']}
        fields={'dice.total':sum(s['dice'].values()),'hand.count':len(s['hand']),
                'opp.threat.lethal':state['could_die_next'],'self.supports.count':state['my_support_count'],
                'opponent.summons.count':state['enemy_summon_count'],
                'plan.turnFlag.quick_switch':any(x['verb']=='switch' and x['features']['fast'] for x in row['legal_actions'])}
        for c in s['characters']:
            for prefix in ['self.characters.'+str(c['id'])]+(['self.active'] if c['active'] else []):
                fields.update({prefix+'.'+k:v for k,v in c.items()})
                fields[prefix+'.alive']=not c['dead']
                fields[prefix+'.equipped.artifact']=any(e['kind']=='equipment' and tag(e['card_id'])=='artifact'
                    and e['ref'].startswith('self/character/'+str(c['index'])+'/') for e in refs.values())
                fields[prefix+'.element']=c['element'].lower()
                fields[prefix+'.equipped.weapon']=any(e['kind']=='equipment' and e['card_id']//1000==311
                    and e['ref'].startswith('self/character/'+str(c['index'])+'/') for e in refs.values())
        enemy=next(c for c in s['enemies'] if c['active'])
        fields['opponent.active.hp']=enemy['hp']
        fields['opponent.active.aura']=enemy['attached'].lower() or 'none'
        fields['self.aliveCount']=sum(not c['dead'] for c in s['characters'])
        fields['self.supports.has.321010']=any(e['side']=='self' and e['kind']=='support' and e['card_id']==321010 for e in refs.values())
        for el in ('Pyro','Electro'):
            fields['dice.'+el.lower()+'+omni']=s['dice'][el]+s['dice']['Omni']
        def check(conds):
            for q in conds:
                if 'anyOf' in q:
                    if not any(check([item]) for item in q['anyOf']):return False
                    continue
                k,v=q['field'],q['value']
                if k.startswith('hand.hasCard.'):fields[k]=hand[int(k.split('.')[-1])]>0
                if isinstance(v,str) and v.startswith('$'):v=fields.get(v[1:])
                if k not in fields or v is None or not OPS[q['op']](fields[k],v):return False
            return True
        def match(a,x,t):
            if a['verb']!={'playCard':'play_card','switchActive':'switch','elementalTuning':'tune',
                            'useSkill':'use_skill','declareEnd':'end_round'}.get(t['action_case']):return False
            if 'skill_type' in t and x['type']!={'normal_attack':'normal','burst':'burst','elemental_skill':'skill'}.get(t['skill_type']):return False
            if t.get('kills') and not x['kills_target']:return False
            if t.get('damage_min',0)>x['expected_damage']+x['reaction_bonus']:return False
            if 'target' in t and refs.get(a.get('target'),{}).get('card_id')!=t['target']:return False
            if 'skill_def_id' in t and key(a)!=t['skill_def_id']:return False
            if 'card_def_id' in t and key(a)!=t['card_def_id']:return False
            if 'card_tag' in t and tag(key(a))!=t['card_tag']:return False
            if 'discard' in t:
                card=refs[a['source']]['card_id']
                if card in t['discard']['forbid_def_ids']:return False
            return True
        rules=sorted(self.plan['rules'],key=lambda t:t['priority'])
        routes=[]
        for intent in self.plan['intents']:
            if intent.get('interrupt_when') and check(intent['interrupt_when']):continue
            if check(intent['entry_when']):
                routes.extend((r['when'],r['then'],'intent/'+intent['id']) for r in intent['rules'])
            for step in intent.get('script',{}).get('steps',[]):
                if step['id']=='cash' or check(intent['entry_when']):
                    routes.append((step['checkpoint'],step['then'],'intent/'+step['id']))
        agenda=[(r['when'],r['then'],'priority/'+str(r['priority'])) for r in rules]
        for conds,t,reason in agenda[:2]+routes+agenda[2:]:
            if not check(conds):continue
            ids=[i for i,(a,x) in enumerate(zip(row['legal_actions'],acts)) if match(a,x,t)]
            if ids:
                preferred=t.get('discard',{}).get('prefer',[])
                def rank(i):
                    card=refs.get(row['legal_actions'][i].get('source'),{}).get('card_id')
                    return (preferred.index(card) if card in preferred else len(preferred),
                            acts[i]['dice_cost'],-acts[i]['expected_damage'])
                return min(ids,key=rank),reason
        raise ValueError('plan exhausted')
