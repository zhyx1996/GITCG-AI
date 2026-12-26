"""Differential test of synthetic snapshots against native 7.3 RPC candidates."""
import argparse
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from .gcg_candidates import Rules, model_row, FACES
from .gcg_service import Board, RoundDefeats


def key(a):
    kind = dict(switch='switchActive', tune='elementalTuning', play_card='playCard',
                use_skill='useSkill', end_round='declareEnd')[a['verb']]
    source = None
    if kind == 'useSkill':
        source = int(a['action_id'].split('/')[1])
    elif kind in ('playCard', 'elementalTuning'):
        source = a['source']
    targets = (a.get('target'), *a.get('extra_targets', [])) if a.get('target') else ()
    return kind, source, targets, FACES.index(a['element'])+1 if kind=='elementalTuning' else None


def check_features(action, check, available):
    """Independent native cost comparison. Accept any legal dice selection."""
    f = action['features']
    req = Counter()
    for kind, n in check['costs']:
        req[kind] += n
    if f['fast'] != check['fast']:
        yield 'speed'
    if (f['energy_cost'], action.get('special_energy_cost', 0), f['same_cost'],
        f['any_cost'], f['elemental_cost']) != (req[9], req[11], req[8], req[0],
                                                 sum(req[i] for i in range(1,8))):
        yield 'cost'
    paid = Counter({face:f['payment_'+face] for face in FACES})
    if (sum(paid.values()) != check['dice'] or f['payment_count'] != check['dice']
            or f['dice_cost'] != check['dice'] or paid-available or any(n<0 for n in paid.values())):
        yield 'payment'
        return
    fixed = Counter({face:req[i] for i,face in enumerate(
        ('cryo','hydro','pyro','electro','anemo','geo','dendro'),1)})
    for face in FACES[:-1]:
        need = fixed.copy()
        need[face] += req[8]
        if sum((need-paid).values()) <= paid['omni']:
            return
    yield 'payment'


def evaluate(lines, expected_starts=None, expected_shards=None):
    """Compare action identity, explicit targets and tune result on sampled snapshots.

    This is a sample of simulator trajectories, not exhaustive rule coverage.
    expected_starts pins the requested game ids so a missing shard cannot pass.
    """
    totals, warnings, categories, issues = Counter(), Counter(), {}, []
    games, decks, shards = {}, set(), {}
    seats_by_deck, trackers = {}, {}
    previous, consumed, skill_counts = {}, {}, {}
    with Rules() as worker:
        for line in lines:
            if not line.strip():
                continue
            f = json.loads(line)
            f.setdefault('shard', 'default')
            if expected_shards is not None and f['shard'] not in expected_shards:
                raise ValueError('fixture shard outside selected --start')
            game, step = f['game'], f['step']
            if type(game) is not int or game < 0 or type(step) is not int or step < 0:
                raise ValueError('invalid game/step')
            if game not in games and step != 0: raise ValueError(f'game {game} did not start at step 0')
            record = games.setdefault(game, dict(steps=set(), decks=set(), rows=0))
            if record.get('final_step') or record.get('shard', f['shard']) != f['shard']:
                raise ValueError('observation after final step or across shards')
            record['shard'] = f['shard']
            record['final_step'] = f.get('final_step')
            if step in record['steps'] or step < record['rows']:
                raise ValueError(f'duplicate or out-of-order observation: game {game}, step {step}')
            record['steps'].add(step)
            record['rows'] += 1
            label = f['deck']
            record['decks'].add(label)
            decks.add((game, label))
            shards.setdefault(f['shard'], set()).add((game, label))
            duel = f['duel']
            seats_by_deck.setdefault(label.split(':')[0], set()).add(duel['controller_id'])
            if 'initial' in f:
                initial = Counter(f['initial'])
            else:
                initial = None
            if step == 0:
                trackers[game] = RoundDefeats()
            b = Board()
            b.feed(dict(duel=f['duel']))
            # Fixture GUIDs are local to a snapshot. Carry only observed
            # public switches, matching the same slot and definition.
            prev = previous.get(game)
            if prev and f.get('previousSwitch'):
                prev.observe_switch()
                consumed[game,prev.raw['viewer']] = {
                    (ref,prev.cards[g]['id']) for g,ref in prev.switch_sources()
                    if g in prev.spent_switch}
            if not prev or prev.raw['duel']['round'] != duel['round']:
                for seat in (1,2):
                    consumed[game,seat] = set()
                    skill_counts[game,seat] = Counter()
            seat = b.raw['viewer']
            for g,ref in b.switch_sources():
                if (ref,b.cards[g]['id']) in consumed[game,seat]:
                    b.spent_switch.add(g)
            current = Counter(f.get('used_skills', []))
            for skill in current - skill_counts[game,seat]:
                b.observe_skill(skill)
            skill_counts[game,seat] = current
            consumed[game,seat] = {(ref,b.cards[g]['id']) for g,ref in b.switch_sources()
                                   if g in b.spent_switch}
            if f.get('final_step'):
                previous.pop(game, None)
            else:
                previous[game] = b
            for i,used in enumerate(f['legend']):
                b.legend_used[(b.raw['viewer']-1+i)%2+1] = used
            msg = dict(type='cost_revise',controller_id=b.raw['viewer'],cost_revise=f['quote'])
            s = b.feed(dict(server_seq=b.seq+1,msg_pack_list=[dict(messages=[msg])]))
            # Synthetic fixtures replace full snapshots and carry only public
            # history; missing round counters remain unknown.
            s['defeated_this_round'] = trackers[game].observe(f['duel'], b.cards)
            if initial is not None:
                ledger = s['card_ledger']
                ledger['known'][0] = True
                ledger['cards'] = [[0, cid, n, 0, 0, 0] for cid,n in sorted(initial.items())]
            b.round_skills.update(f.get('used_skills', []))
            row = model_row(b,s,worker)
            warnings.update(row['_capture_meta']['warnings'])
            # Different payment choices may yield the same comparison key.
            # Multiplicity is not part of the action-set comparison.
            actual = set(map(key,row['legal_actions']))
            expected = {(k,src,tuple(ts),el) for k,src,ts,el in f['expected']}
            totals.update(states=1,exact=int(actual==expected))
            # Some native RPCs omit the main-target id for a forced active
            # skill. Record that wire representation difference separately.
            active = 'opponent/character/' + str(next(e for e in row['entities'] if e['side']=='opponent'
                and e['kind']=='character' and e['features'].get('active'))['features']['slot'])
            def normalized(xs, count=False):
                out=set()
                for k,src,ts,el in xs:
                    if count and k=='useSkill' and not ts: totals['implicit_target_skills']+=1
                    out.add((k,src,(active,) if k=='useSkill' and not ts else ts,el))
                return out
            actual_n = normalized(actual,count=True)
            expected_n = normalized(expected)
            totals['normalized_exact'] += int(actual_n==expected_n)
            if 'checks' in f:
                checks = {}
                for (k,src,ts,el),check in zip(f['expected'], f['checks'], strict=True):
                    identity, = normalized([(k,src,tuple(ts),el)])
                    checks.setdefault(identity, []).append(check)
                available = Counter(FACES[n-1] for field in duel['field_list']
                                    if field['controller_id']==duel['controller_id']
                                    for n in field['dice_side_list'])
                faults = {}
                for action in row['legal_actions']:
                    identity, = normalized([key(action)])
                    if identity not in checks:
                        continue
                    totals['variants_checked'] += 1
                    errors = min((list(check_features(action,c,available))
                                  for c in checks[identity]),key=len)
                    for error in errors:
                        faults.setdefault(identity,set()).add(error)
                totals['strict_states'] += 1
                totals['strict_exact'] += int(actual_n==expected_n and not faults)
                for (k,src,ts,el),errors in faults.items():
                    for tag in sorted(errors):
                        totals[tag+'_mismatch'] += 1
                        issues.append(dict(game=game,step=step,deck=label,tag=tag,kind=k,
                                           source=src,targets=list(ts),element=el))
            for tag,items in [('hit',expected_n&actual_n),('miss',expected_n-actual_n),('extra',actual_n-expected_n)]:
                totals[tag] += len(items)
                for k,src,ts,el in sorted(items,key=str):
                    categories.setdefault(k,Counter())[tag]+=1
                    if tag!='hit':
                        entity = next((e for e in row['entities'] if e['ref']==src),{})
                        issues.append(dict(game=game,step=step,deck=f['deck'],tag=tag,
                                           kind=k,id=entity.get('card_id',src),targets=list(ts),element=el))
            if row['_capture_meta'].get('rules') != 'v7.3.0': raise ValueError('unexpected rule version')
    shard_identity_overlap=sum(len(set(shards[a])&set(shards[b])) for a in shards for b in shards if a<b)
    requested = sorted(games) if expected_starts is None else list(expected_starts)
    missing = sorted(set(requested)-games.keys())
    unexpected = sorted(games.keys()-set(requested))
    incomplete = sorted(gr for gr,r in games.items() if r['final_step'] is False or r['steps'] != set(range(r['rows'])))
    return dict(games=len(games),decks=len(decks),totals=totals,categories=categories,warnings=warnings,issues=issues,
                coverage=dict(requested=len(requested),missing_games=missing,unexpected_games=unexpected,missing_shards=sorted(set(expected_shards or [])-set(shards)),
                              incomplete_games=incomplete,shards=sorted(shards),shard_identity_overlap=shard_identity_overlap,
                              distinct_decks=len({label.partition(':')[0] for _,label in decks}),distinct_decks_both_seats=sum(seats=={1,2} for seats in seats_by_deck.values())))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',nargs='+',help='one or more fixture JSONL files')
    parser.add_argument('--start',type=int,action='append',help='expected global game id, repeat for each game/shard range')
    parser.add_argument('--count',type=int,help='each --start covers count consecutive game ids')
    parser.add_argument('--output',type=Path,help='write summary JSON here instead of stdout')
    a=parser.parse_args()
    if a.count is not None and (a.count<0 or not a.start):parser.error('--count needs --start and must be nonnegative')
    expected=list(chain.from_iterable(range(s,s+a.count) for s in a.start)) if a.count is not None else a.start
    if expected is not None and len(set(expected))!=len(expected):parser.error('overlapping --start ranges')
    def rows():
        for p in a.input:
            with open(p,encoding='utf-8-sig') as fp:
                yield from fp
    result=evaluate(rows(), expected, set(a.start) if a.start else None)
    text=json.dumps(result,ensure_ascii=False)
    if a.output:
        a.output.write_text(text+'\n',encoding='utf-8')
    else:print(text)
