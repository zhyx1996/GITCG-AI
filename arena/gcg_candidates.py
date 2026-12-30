"""Offline, partial candidate reconstruction. Never authorize live play."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import os
import subprocess
from .protocol_input import FACES, context
from .gcg_model_input import board_state_to_row

def payment(cost, dice, energy, special=None):
    req = Counter()
    for x in cost:
        k,n=x['key'],x['value']
        if k not in (1,3,10,19,20,*range(11,18)) or type(n)!=int or n<0:
            return
        req[k]+=n
    if req[1]>energy:
        return
    if any(req[k]>(special or {}).get(k,0) for k in (19,20)):
        return
    count=sum(req.values())-req[1]-req[19]-req[20]
    if count>len(dice):
        return
    fixed=Counter({FACES[k-11]:v for k,v in req.items() if 11<=k<=17})
    choices=[]
    for pay in combinations(dice,count):
        paid=Counter(pay)
        for face in FACES[:-1] if req[3] else ('omni',):
            needed=fixed.copy()
            needed[face]+=req[3]
            if sum((needed-paid).values())<=paid['omni']:
                choices.append(paid)
                break
    if not choices:
        return
    paid=min(choices,key=lambda c:c['omni'])
    return dict(dice_cost=count,energy_cost=req[1],same_cost=req[3],any_cost=req[10],
                elemental_cost=sum(fixed.values()),payment_count=count,
                **{'payment_'+f:paid[f] for f in FACES}),next(iter(fixed),None)


class Rules:
    """One sequential worker per stream. Only public projections cross the pipe."""

    def __enter__(self):
        self.process = subprocess.Popen(
            ['node', str(Path(__file__).with_name('piovium') / 'project.mjs')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf8',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0)
        return self

    def __exit__(self, *exc):
        p = self.process
        p.stdin.close()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()

    def project(self, row):
        request = {k: row[k] for k in ('entities', 'resources', 'global')}
        request['defeated'] = row.get('_capture_meta', {}).get('defeated_this_round')
        request['legend'] = row.get('card_ledger', {}).get('legend')
        ledger = row.get('card_ledger') or {}
        if ledger.get('known', [False])[0]:
            request['initial'] = [cid for side,cid,n,*_ in ledger['cards'] if side==0 for _ in range(n)]
        request['spentSwitch'] = row.get('_capture_meta', {}).get('spent_switch', [])
        request['attachments'] = row.get('_capture_meta', {}).get('hand_mods', {})
        p = self.process
        p.stdin.write(json.dumps(request, allow_nan=False) + '\n')
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError('Piovium worker exited. Run npm ci --prefix arena/piovium')
        return json.loads(line)


def resolve(row, state, side, projected):
    """Join rule targets to viewer quotes by instance, never by hand definition alone."""
    q = state['cost_revision']
    ent = {e['ref']: e for e in row['entities']}
    active = next(e for e in ent.values() if e['side']=='self' and e['kind']=='character'
                  and e['features']['active'])
    source = active['ref']
    hand = side['hand_zone']['card_list']
    ids = side['character_zone']['card_list']
    team = ent['self']['features']
    dice = [face for face in FACES for _ in range(team.get('dice_'+face, 0))]
    if len(dice) != team['dice_count']:
        return []
    special = {key:r['value'] for key,name in ((19,'fightingSpirit'),(20,'serpentsSubtlety'))
               for r in row['resources'] if r['owner']==source and r['name']==name}
    limited = {entry.get('skill_id') for limits in state.get('skill_limits', {}).values()
               for entry in limits if entry.get('limits_list')}
    actions = []
    for a in projected:
        kind, targets = a['type'], a['targets']
        if any(t not in ent for t in targets):
            continue
        if kind == 'declareEnd':
            action = dict(verb='end_round')
            quotes = [dict(cost_list=[])]
        elif kind == 'switchActive':
            slot = ent[targets[0]]['features']['slot']
            action = dict(verb='switch', source=source)
            quotes = [x for x in q.get('select_on_stage_cost_list', []) if x.get('card_guid')==ids[slot]]
        elif kind == 'useSkill':
            if a['skill']==11162 and 11162 in state.get('used_skills', ()):
                continue
            if 'can_use_skill_id_list' in q and a['skill'] not in q['can_use_skill_id_list']:
                continue
            if not q.get('is_can_attack') or a['skill'] in limited:
                continue
            action = dict(verb='use_skill', source=source, action_id='skill/'+str(a['skill']))
            quotes = [x for x in q.get('skill_costs', []) if x.get('skill_id')==a['skill']]
        elif kind in ('playCard', 'elementalTuning'):
            card = ent[a['source']]
            slot = card['features']['slot']
            cid = card['card_id']
            if kind == 'elementalTuning':
                # Open-Shen CostRevise maps a hand instance to its tuned face.
                # An empty map also occurs on recordings with successful tuning.
                overrides = [x.get('value') for x in q.get('reboot_dice_side_list', [])
                             if x.get('key') == hand[slot]]
                if overrides and (len(overrides)!=1 or overrides[0] not in range(1,9)):
                    continue
                element = FACES[overrides[0]-1] if overrides else a.get('element')
                if element not in FACES:
                    continue
                allowed = set(dice) if a['any'] else set(dice)-{element, 'omni'}
                for face in sorted(allowed):
                    cost, _ = payment([dict(key=10,value=1)], [face], 0)
                    actions.append(dict(verb='tune',source=card['ref'],element=element,
                                        features=dict(cost, fast=1),allow_tuning_any_dice=bool(a['any'])))
                continue
            if 'can_use_hand_card_id_list' in q and cid not in q['can_use_hand_card_id_list']:
                continue
            action = dict(verb='play_card', source=card['ref'], action_id='card/'+str(cid))
            quotes = [x for x in q.get('play_card_cost_list', [])
                      if x.get('card_guid')==hand[slot] and x.get('card_id')==cid]
        else:
            continue
        if kind == 'useSkill' and quotes and all(x.get('cost_list') == quotes[0].get('cost_list') for x in quotes):
            quotes = quotes[:1]
        if len(quotes)!=1 or 'cost_list' not in quotes[0]:
            continue
        costs = quotes[0]['cost_list']
        # The simulator encodes only one fixed element per base action. Never
        # collapse a mixed requirement into a larger single-element payment.
        if len({c["key"] for c in costs if 11 <= c["key"] <= 17 and c["value"]}) > 1:
            continue
        pay = payment(costs, dice, active['features'].get('energy',0), special)
        if not pay:
            continue
        features, element = pay
        action['features'] = dict(features, fast=a['fast'])
        if element:
            action['element'] = element
        resource = sum(x['value'] for x in costs if x['key'] in (19,20))
        if resource:
            action['special_energy_cost'] = resource
        if targets:
            action['target'] = targets[0]
            if len(targets)>1:
                action['extra_targets'] = targets[1:]
        actions.append(action)
    return actions


def visible_quotes(row, field, revision):
    """Unambiguous viewer prices, before affordability and legality filters."""
    from bridge import ELEMENTS
    mapping = {1: 9, 3: 8, 10: 0, 19: 11, 20: 11}
    mapping.update({11+i: ELEMENTS.index(face)+1 for i, face in enumerate(FACES[:7])})
    result = []
    def add(owner, variants):
        costs = set()
        for v in variants:
            if not isinstance(v.get("cost_list"), list):
                return
            cost = [0]*12
            for part in v["cost_list"]:
                k, n = part.get("key"), part.get("value")
                if type(k) is not int or k not in mapping or type(n) is not int or not 0 <= n < 2**31:
                    return
                cost[mapping[k]] += n
            costs.add(tuple(cost))
        if len(costs) == 1:
            result.append([owner, list(costs.pop())])
    for obj in row["entities"]:
        if obj["side"] != "self" or obj["kind"] not in ("hand_card","character"):
            continue
        hand = obj["kind"] == "hand_card"
        zone = "hand_zone" if hand else "character_zone"
        ids = field.get(zone, {}).get("card_list", [])
        slot = obj["features"]["slot"]
        if not 0 <= slot < len(ids) or not ids[slot] or not obj.get("card_id"):
            continue
        group = "play_card_cost_list" if hand else "select_on_stage_cost_list"
        add(obj["ref"], (v for v in revision.get(group, []) if v.get("card_guid") == ids[slot]
                         and (not hand or v.get("card_id") == obj["card_id"])))
    skills = revision.get("skill_costs", [])
    for key in sorted({v["skill_id"] for v in skills if type(v.get("skill_id")) is int and v["skill_id"] > 0}):
        add(key, (v for v in skills if v.get("skill_id") == key))
    return result


def model_row(board, state, rules):
    if not state or state['seq'] != board.seq:
        raise ValueError('board/state mismatch')
    row = board_state_to_row(state, context_record=context(board.raw))
    q = state.get('cost_revision')
    meta = row['_capture_meta']
    meta.update(defeated_this_round=state.get('defeated_this_round'), rules='v7.3.0', seq=state['seq'], quote=q and q['seq'], partial=True, decision_ready=False,
                warnings=list(state['warnings']), skipped_numbers=state['skipped_numbers'])
    # Preserve the original slot even if two cards have the same definition.
    # Missing attachment instances mean unknown, not a confirmed clean card.
    viewer = board.raw['viewer']
    field = board.fields.get(viewer, {})
    meta['hand_mods'] = {}
    for slot, guid in enumerate(field.get('hand_zone', {}).get('card_list', [])):
        ids = [board.cards.get(g, {}).get('id')
               for g in board.attachments.get((viewer, str(guid)), [])]
        if all(ids):
            meta['hand_mods'][slot] = ids
        else:
            meta['warnings'].append('missing_hand_attachment')
    if row['phase'] in ('forced_switch', 'choose_active'):
        # V2 only learned ordinary actions. Keep free selections out of the paid switch mask.
        own = [e for e in row['entities'] if e['kind']=='character' and e['side']=='self']
        if (row['phase']=='forced_switch' and row['global'].get('own_turn')
                or row['phase']=='choose_active' and not any(e['features']['active'] for e in own)):
            meta['active_choices'] = [e['ref'] for e in own if e['features'].get('alive')]
    if (not q or state['visible']['phase']!='action' or not row['global'].get('own_turn')
            or state['winner'] is not None):
        return row
    if q["seq"] != state["seq"] and state.get("cost_verified_seq") != state["seq"]:
        return row
    meta["visible_quotes"] = visible_quotes(row, field, q)
    for side in ('self','opponent'):
        active = [e for e in row['entities'] if e['kind']=='character' and e['side']==side
                  and e['features']['active'] and e['features'].get('alive')]
        if len(active)!=1:
            meta['warnings'].append('missing_live_active')
            return row
    meta['spent_switch'] = [ref for g,ref in board.switch_sources() if g in board.spent_switch]
    result = rules.project(row)
    if 'error' in result:
        meta['warnings'].append('rules_error:'+result['error'])
        return row
    meta['buttons'] = result.get('buttons', [])
    meta['warnings'].extend(result['issues'])
    actions = resolve(row, dict(state, used_skills=board.round_skills), board.fields[state['viewer']], result['actions'])
    row['legal_actions'] = actions
    for key,verb in [('can_skill','use_skill'),('can_switch','switch'),('can_play','play_card')]:
        row['global'][key] = int(any(a['verb']==verb for a in actions))
    return row


def candidates(b, s):
    with Rules() as rules:
        return model_row(b,s,rules)['legal_actions'] if s else []


def rows(lines):
    from .gcg_service import Board
    b = Board()
    with Rules() as rules:
        for line in lines:
            s = b.feed(json.loads(line))
            if s:
                yield model_row(b,s,rules)


def capture_engine(checkpoint):
    """Keep the checkpoint's own BGE and supplemental definitions."""
    from agents.inference import Inference
    engine = Inference(checkpoint=checkpoint)
    if engine.catalog.rules != "v7.3.0":
        # Legacy standalone checkpoints use the process-wide default catalog.
        # Only these need the stock 7.3 definitions on this capture path.
        if hasattr(engine.catalog, "tuned_encoder"):
            raise ValueError("capture and tuned catalog versions differ")
        from nextgen.catalog import Catalog
        engine.catalog = Catalog(rules="v7.3.0")
        if hasattr(engine.policy, "hand_projection"):
            from nextgen.v33_catalog import extend
            extend(engine.catalog)
    return engine


def review(lines, checkpoint):
    import torch
    from .advice_policy import score_actions
    engine = capture_engine(checkpoint)
    for row in rows(lines):
        actions = row['legal_actions']
        if not actions:
            continue
        with torch.inference_mode():
            actions, scores, _ = score_actions(row, engine)
            if not torch.isfinite(scores).all():
                raise ValueError('non-finite action scores')
            missing = sorted({e['card_id'] for e in row['entities']
                              if e.get('card_id') and not engine.catalog.position(e['card_id'])})
            yield dict(missing_card_vectors=missing, **row['_capture_meta'], best=int(scores.argmax()), actions=actions)


if __name__=='__main__':
    import argparse
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='decoded JSONL, or - for stdin')
    parser.add_argument('checkpoint', nargs='?', help='omit to emit V2 input rows')
    args = parser.parse_args()
    with (sys.stdin if args.input=='-' else open(args.input, encoding='utf8')) as fp:
        for r in (review(fp,args.checkpoint) if args.checkpoint else rows(fp)):
            print(json.dumps(r,allow_nan=False), flush=True)
