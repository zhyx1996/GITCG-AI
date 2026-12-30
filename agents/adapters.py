"""Pure view conversions. Never consume the opponent RPC, hidden state or engine preview."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import operator
import re
import subprocess

from bridge import ELEMENTS
from teacher.view import load_cards, compact
from teacher.rules import links
from teacher.collect import rule

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'.assets/agents'
DECKS=json.loads((ROOT/'decks.json').read_bytes())
# Only these presets have a strategy in the pinned deck.js. Keep the order
# stable for seeded PPO schedules, independent of additions to the deck library.
EXPERT_DECKS = ("raiden", "iansan", "moonbloom", "mozailu", "ailin", "consecrated")
SELECTABLE_DECKS = {**DECKS, **json.loads((ROOT/'community.json').read_bytes())}
CN="冰水火雷风岩草"
EL=[x.title() for x in ELEMENTS]
CARDS=lru_cache(maxsize=1)(load_cards)

def desc(i):
    return CARDS().get(str(i),'未知')

def key(a):
    return int(a.get('action_id','0').split('/')[-1])

def damage(text):
    m=re.search(r'造成(\d+)点([冰水火雷风岩草物])',text)
    if not m:return 0,''
    return int(m[1]),EL[CN.index(m[2])] if m[2] in CN else ''

def board(row):
    refs={e['ref']:e for e in row['entities']}
    def chars(side):
        out=[]
        for ref,e in refs.items():
            if e['kind']!='character' or e['side']!=side:continue
            f=e['features']
            states=[desc(s['card_id']).split()[0] for k,s in refs.items() if k.startswith(ref+'/')]
            aura=[el for el in EL if f.get('aura_'+el.lower())]
            cid=e['card_id']
            out.append(dict(id=cid,defId=cid,index=f['slot'],name=desc(cid).split()[0],
                element=EL[cid//100%10-1],hp=f['hp'],maxHp=f['max_hp'],energy=f['energy'],
                maxEnergy=f['max_energy'],active=bool(f['active']),dead=not f['alive'],
                frozen='冻结' in states,satied='饱腹' in states,attached=next(iter(aura),''),aura=aura,states=states))
        return out
    me,opp=chars('self'),chars('opponent')
    team=refs['self']['features']
    quicken=next((e for e in refs.values() if e.get('card_id')==117 and e['side']=='self'),None)
    return dict(quicken=dict(known=not quicken or 'uses' in quicken['features'],charges=quicken['features'].get('uses') if quicken else 0),phase='board',turn='user',round=row['global']['round'],characters=me,enemies=opp,
                active=next(i for i,c in enumerate(me) if c['active']),diceKnown=True,
                dice={e:team['dice_'+e.lower()] for e in EL},
                hand=[dict(name=desc(e['card_id']).split()[0],cost=e['features'].get('cost',0),id=e['card_id'])
                      for e in refs.values() if e['kind']=='hand_card'],
                enemyEnded=bool(row['global']['opp_ended_round']))

def reaction(el,attached):
    if not el or not attached or el==attached:return 0
    if el=='Anemo' or 'Dendro' in [el,attached] and ('Cryo' in [el,attached] or el=='Geo'):return 0
    return 2 if 'Pyro' in (el,attached) and 'Dendro' not in (el,attached) and el!='Geo' else 1

def vectors(row,s):
    refs={e['ref']:e for e in row['entities']}
    me=s['characters'][s['active']]
    enemy=next(c for c in s['enemies'] if c['active'])
    def hp(c):return c['hp']/max(c['maxHp'],1)
    def energy(c):return c['energy']/max(c['maxEnergy'],1)
    dice=s['dice']
    state=dict(turn=s['round'],active_hp=me['hp'],active_hp_ratio=hp(me),active_energy_ratio=energy(me),
               active_frozen=me['frozen'],dice_total=sum(dice.values()),dice_omni=dice['Omni'],
               dice_matching=dice[me['element']],hand_count=len(s['hand']),hand_known=sum(desc(h['id'])!='未知' for h in s['hand'])/max(1,len(s['hand'])),
               enemy_attached_any=bool(enemy['aura']),enemy_attached_element=enemy['attached'],
               enemy_active_hp_ratio=hp(enemy),enemy_active_energy_ratio=energy(enemy),
               enemy_active_frozen=enemy['frozen'],my_element=me['element'],enemy_element=enemy['element'],
               characters={'user':s['characters']},switch_cost=1)
    for prefix,side,chars in [('my_','self',s['characters']),('enemy_','opponent',s['enemies'])]:
        state[prefix+'alive']=sum(not c['dead'] for c in chars)
        state[prefix+'hp_ratio']=sum(c['hp'] for c in chars)/sum(c['maxHp'] for c in chars)
        for zone in ('summon','support'):
            entities=[e for e in refs.values() if e['side']==side and e['kind']==zone]
            state[prefix+zone+'_count']=len(entities)
            state[prefix+zone+'_counter']=sum(e['features'].get('uses',0) for e in entities)
            for e in entities:
                v,el=damage(desc(e['card_id']))
                if zone=='summon':state[prefix+'summon_damage']=state.get(prefix+'summon_damage',0)+v
                if '结束阶段' in desc(e['card_id']):
                    state[prefix+'end_damage']=state.get(prefix+'end_damage',0)+v
                    heal=re.search(r'治疗(\d+)点',desc(e['card_id']))
                    if heal:state[prefix+'end_heal']=state.get(prefix+'end_heal',0)+int(heal[1])
                    if el:
                        k=prefix+'end_element_'+el
                        state[k]=state.get(k,0)+v
                        other=enemy if side=='self' else me
                        state[prefix+'end_reaction']=max(state.get(prefix+'end_reaction',0),reaction(el,other['attached']))
        state[prefix+'role_states']=sum(len(c['states']) for c in chars if c['active'])
        faction=[e for e in refs.values() if e['ref'].startswith(side+'/combat_status/')]
        state[prefix+'faction_states']=len(faction)
        state[prefix+'faction_counters']=sum(e['features'].get('uses',0) for e in faction)
        state[prefix+'summon_unknown']=sum(desc(e['card_id'])=='未知' for e in entities)
    state['enemy_freeze_risk']={me['attached'],enemy['element']}=={'Hydro','Cryo'}
    state['enemy_reaction_bonus']=reaction(enemy['element'],me['attached'])
    state['my_attached_element']=me['attached']
    threat=0 if s['enemyEnded'] or enemy['frozen'] else 3+reaction(enemy['element'],me['attached'])
    state.update(enemy_threat=threat,active_in_danger=threat>=me['hp'],could_die_next=threat>=me['hp'])
    acts=[]
    for a in row['legal_actions']:
        typ=a['verb']
        text=desc(key(a))
        if typ=='use_skill':typ={'普通攻击':'normal','元素爆发':'burst'}.get(links()[0].get(str(key(a))),'skill')
        if typ=='end_round':typ='end'
        cost=a['features']['dice_cost']
        v,el=damage(text) if typ in ('normal','burst','skill') else (0,'')
        bonus=reaction(el,enemy['attached'])
        slot=refs.get(a.get('target'),{}).get('features',{}).get('slot',0)
        target=s['characters'][slot] if typ=='switch' else me
        card=typ=='play_card'
        heal='治疗' in text
        val=int(card)*(1+('抽' in text or '抓' in text)+('骰' in text)+('护盾' in text or heal))
        acts.append(dict(type=typ,dice_cost=cost,affordable=True,expected_damage=v,damage_element=el,
            reaction_bonus=bonus,kills_target=v+bonus>=enemy['hp'],is_switch=typ=='switch',switch_index=slot,
            switch_frozen=target['frozen'],switch_gain=max(0,target['hp']-me['hp']),target_hp_ratio=hp(enemy),
            self_hp_ratio=hp(target),element_matches_active=me['element']==el,is_active_action=bool(v),
            card_cost=cost if card else 0,card_value=val,card_effect=text if card else '',
            card_needs_target=card and bool(a.get('target')),card_is_support=' support ' in text,
            card_is_equipment=' equipment ' in text,card_is_event=' eventCard ' in text,
            card_has_damage=card and '伤害' in text,card_has_heal=card and heal,
            card_has_draw=card and ('抓' in text or '抽' in text),card_has_dice=card and '骰' in text))
    state.update(lethal_available=any(a['kills_target'] for a in acts),reaction_bonus=reaction(me['element'],enemy['attached']),
                 hand_value=sum(a['card_value'] for a in acts),hand_best_value=max(a['card_value'] for a in acts),
                 defense_available=any(a['card_has_heal'] for a in acts))
    return [state,acts]

class Script:
    def __init__(self,kind,deck):
        self.kind=kind
        self.accepted=False
        self.worker=subprocess.Popen(['node',str(ROOT/'worker.cjs'),str(DATA),kind,deck],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',
                                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def close(self):
        # A VM timeout can leave the Node process wedged in the strategy call.
        # Closing stdin is not enough: terminate it so a failed rollout cannot
        # leak workers across retries or hold the match teardown for 5 seconds.
        try:
            self.worker.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.worker.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait(timeout=2)
        try:
            self.worker.stdout.close()
        except (OSError, ValueError):
            pass
    def choose(self,row):
        s=board(row)
        for i,mods in enumerate(row.get('own_modifiers',[])):
            bag=Counter()
            for m in mods:bag[m['id']]+=m['count']
            h=s['hand'][i]
            h['attachments']=dict(source='native',reduction=bag[202],increase=bag[201],
                empowered=bool(bag[206]),noTuning=bool(bag[207]),effectless=bool(bag[208]))
            h['cost']=max(0,h['cost']+bag[201]-bag[202])
        s['quotes']={dict(普通攻击='NA',元素战技='E',元素爆发='Q',特技='T').get(links()[0].get(str(key(a))),'-'):a['features']['dice_cost']
            for a in row['legal_actions'] if a['verb']=='use_skill'}
        s['accepted']=self.accepted
        out=self.query(s if self.kind=='expert' else vectors(row,s))
        if self.kind=='dstcg':
            if not out['mode'].startswith('model'):raise ValueError('MLP unavailable')
            return out['chosen'],out['mode']
        self.accepted=False
        raw=out['raw']
        for j,a in enumerate(row['legal_actions']):
            verb=a['verb']
            if raw['type']!={'use_skill':'skill','end_round':'end','play_card':'card'}.get(verb,verb):continue
            if verb=='switch' and raw['target']!=int(a['target'].split('/')[-1]):continue
            if verb=='use_skill':
                typ=links()[0].get(str(key(a)))
                symbol='CA' if key(a)==13102 else {'普通攻击':'NA','元素战技':'E','元素爆发':'Q','特技':'T'}.get(typ,'?')
                if raw.get('skill')!=symbol:continue
            if verb in ('play_card','tune'):
                if not a.get('source','').startswith('self/hand_card/'):continue
                if int(a['source'].split('/')[-1])!=raw.get('index',out.get('hand')):continue
                if isinstance(raw.get('target'),int) and not a.get('target','').endswith('/'+str(raw['target'])):continue
            self.accepted=True
            return j,'deck/'+raw['type']
        return rule(row['legal_actions']),'fallback/'+raw['type']


    def query(self,payload):
        self.worker.stdin.write(compact(payload)+'\n')
        self.worker.stdin.flush()
        out=json.loads(self.worker.stdout.readline())
        if 'error' in out:raise RuntimeError(str(out)[:350])
        return out
