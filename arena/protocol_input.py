"""Adapt decoded client GCG messages to (a) a lossless context record and
(b) the model's visible input.

Input is one gcg-raw-v1 line per message, as written by
research/GGScanner/tools/export_gcg.py:

    python -m arena.protocol_input raw.jsonl > context.jsonl

context() keeps every field the client sent, including unknown token keys and
zones the model does not use yet. It only normalises names and marks which
entries the client already redacted.

model_input() projects that context to the whitelist the Transformer consumes
(arena/visible_snapshot.py). Use it right before inference so a new rule or card
mechanism can be added without touching the capture path.
"""
import json
import sys
from .visible_snapshot import snapshot

FACES = 'cryo hydro pyro electro geo dendro anemo omni'.split()
PHASES = {1:'start', 2:'draw', 3:'choose_active', 4:'dice', 5:'action', 6:'end',
          7:'die', 8:'fin', 9:'pre_main', 10:'reroll_dice', 11:'switch_hands',
          12:'select_card'}
CHARACTER_TOKENS = {1:'hp', 2:'max_hp', 4:'energy', 5:'max_energy',
                    6:'round_count', 7:'shield', 8:'life', 16:'counter',
                    28:'special_energy', 29:'max_special_energy',
                    30:'skirk_special_energy', 31:'max_skirk_special_energy'}
CHARACTER_TOKENS.update({i:'aura_'+face for i, face in enumerate(FACES[:7], 9)})
CARD_TOKENS = {1:'hp', 2:'max_hp', 4:'energy', 5:'max_energy', 6:'round_count',
               7:'shield', 8:'life', 16:'counter'}


def uint(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError('invalid unsigned integer')
    return value


def raw_tokens(card, known):
    """Keep every token key; add a readable alias when the key is known."""
    out = {}
    for token in card.get('token_list', []):
        key, value = uint(token['key']), uint(token['value'])
        if str(key) in out:
            raise ValueError('duplicate token')
        out[str(key)] = value
        if key in known:
            out[known[key]] = value
    return out


def zone_refs(field, zone):
    refs = field.get(zone, {}).get('card_list', [])
    if not isinstance(refs, list):
        raise ValueError(zone)
    return refs


def attachments_by_owner(field):
    groups = {}
    for owner, zone in field.get('modify_zone_map', {}).items():
        groups[uint(int(owner))] = [uint(ref) for ref in zone.get('card_list', [])]
    return groups


def side_context(field, cards, own):
    hand = zone_refs(field, 'hand_zone')
    dice = field.get('dice_side_list', [])
    # Zero is an empty fixed slot on a viewer's own dice list; ignore it in
    # context but never allow unknown non-zero faces.
    if any(not 0 <= uint(d) <= 8 for d in dice):
        raise ValueError('unknown dice face')
    dice = [uint(d) for d in dice if uint(d) != 0]
    side = dict(
        deck_count=uint(field.get('deck_card_num', 0)),
        dice_count=uint(field.get('dice_count', len(dice))),
        ended_round=bool(field.get('is_passed', False)),
        hand_count=len(hand),
        dice=[uint(d) for d in dice],
        hand=[], characters=[], summons=[], supports=[], statuses=[],
    )
    if own:
        side['dice_face_counts'] = {'dice_'+face: dice.count(i)
                                    for i, face in enumerate(FACES, 1)}
    attached = attachments_by_owner(field)

    def modifiers(ref):
        result = []
        for child in attached.get(uint(ref), []):
            item = cards.get(child, {})
            if not item.get("id") or not (own or item.get("is_show") is True):
                return {}
            result.append(dict(id=uint(item["id"]), tokens=raw_tokens(item, {})))
        return {"modifiers": result} if result else {}

    for slot, ref in enumerate(hand):
        card = cards.get(uint(ref), {})
        shown = own or card.get('is_show') is True
        side['hand'].append(dict(slot=slot, shown=shown,
                                 card_id=uint(card['id']) if shown else None,
                                 tokens=raw_tokens(card, CARD_TOKENS),
                                 **(modifiers(ref) if own else {})))
    active = uint(field.get('on_stage_character_guid', 0))
    for slot, ref in enumerate(zone_refs(field, 'character_zone')):
        card = cards.get(uint(ref), {})
        shown = card.get('is_show') is True
        entry = dict(slot=slot, shown=shown, active=uint(ref) == active,
                     card_id=uint(card['id']) if shown else None,
                     tokens=raw_tokens(card, CHARACTER_TOKENS), attachments=[])
        for index, attachment in enumerate(attached.get(uint(ref), [])):
            attached_card = cards.get(uint(attachment), {})
            visible = own or attached_card.get('is_show') is True
            entry['attachments'].append(dict(
                index=index, shown=visible,
                card_id=uint(attached_card['id']) if visible else None,
                tokens=raw_tokens(attached_card, CARD_TOKENS),
                **(modifiers(attachment) if visible else {})))
        side['characters'].append(entry)
    for zone, key in (('summon_zone', 'summons'), ('assist_zone', 'supports'),
                      ('on_stage_zone', 'statuses')):
        for slot, ref in enumerate(zone_refs(field, zone)):
            card = cards.get(uint(ref), {})
            shown = card.get('is_show') is True
            side[key].append(dict(slot=slot, shown=shown,
                                  card_id=uint(card['id']) if shown else None,
                                  tokens=raw_tokens(card, CARD_TOKENS),
                                  **(modifiers(ref) if shown else {})))
    return side


def context(record):
    """Lossless normalisation of one decoded client message."""
    if record.get('schema') != 'gcg-raw-v1':
        raise ValueError('expected gcg-raw-v1')
    duel, viewer = record['duel'], uint(record['viewer'])
    if viewer not in (1, 2):
        raise ValueError('ambiguous player perspective')
    cards, seen = {}, set()
    for card in duel.get('card_list', []):
        guid = uint(card['guid'])
        if not guid or guid in seen:
            raise ValueError('ambiguous card reference')
        seen.add(guid)
        cards[guid] = card
    out = dict(schema='gcg-context-v1', viewer=viewer, round=uint(duel['round']),
               phase=PHASES.get(uint(duel.get('phase', {}).get('phase_type', 0))),
               phase_type=uint(duel.get('phase', {}).get('phase_type', 0)))
    if 'server_seq' in duel:
        out['server_seq'] = uint(duel['server_seq'])
    if uint(duel.get('cur_controller_id', 0)) in (1, 2):
        out['own_turn'] = uint(duel['cur_controller_id']) == viewer
    for field in duel['field_list']:
        seat = uint(field['controller_id'])
        if seat not in (1, 2):
            raise ValueError('ambiguous seat')
        out['self' if seat == viewer else 'opponent'] = side_context(field, cards, seat == viewer)
    if 'self' not in out or 'opponent' not in out:
        raise ValueError('expected both seats')
    return out


def model_input(record, *, phase=None):
    """Project a context record to the model whitelist (arena/visible_snapshot)."""
    row = context(record) if record.get('schema') == 'gcg-raw-v1' else record
    if row.get('schema') != 'gcg-context-v1':
        raise ValueError('expected gcg-context-v1')
    state = dict(round=row['round'])
    if 'own_turn' in row:
        state['own_turn'] = row['own_turn']
    if 'ended_round' in row['opponent']:
        state['opp_ended_round'] = row['opponent']['ended_round']
    entities = []
    for side in ('self', 'opponent'):
        data = row[side]
        if side == 'self':
            if data['dice_count'] != len(data['dice']):
                raise ValueError('inconsistent dice count')
        team = dict(deck_count=data['deck_count'], dice_count=data['dice_count'],
                    hand_count=data['hand_count'], summon_count=len(data['summons']),
                    support_count=len(data['supports']), status_count=len(data['statuses']))
        if side == 'self':
            team.update(data['dice_face_counts'])
        entities.append(dict(side=side, kind='team', features=team))
        if side == 'self':
            for card in data['hand']:
                item = dict(side=side, kind='hand_card', features=dict(slot=card['slot']))
                if card['card_id'] is not None:
                    item['card_id'] = card['card_id']
                entities.append(item)
        for slot, char in enumerate(data['characters']):
            features = dict(slot=slot, hidden=int(not char['shown']),
                            active=int(char['active']))
            for key in ('hp', 'max_hp', 'energy', 'max_energy'):
                if key in char['tokens']:
                    features[key] = char['tokens'][key]
            for face in FACES[:7]:
                features['aura_'+face] = int(char['tokens'].get('aura_'+face, 0) > 0)
            for key in ('special_energy', 'max_special_energy',
                        'skirk_special_energy', 'max_skirk_special_energy'):
                if key in char['tokens']:
                    features[key] = char['tokens'][key]
            if 'hp' in features:
                features['alive'] = int(features['hp'] > 0)
            item = dict(side=side, kind='character', features=features)
            if char['card_id'] is not None:
                item['card_id'] = char['card_id']
            entities.append(item)
        for zone, kind in (('summons', 'summon'), ('supports', 'support'),
                           ('statuses', 'status')):
            for card in data[zone]:
                item = dict(side=side, kind=kind,
                            features=dict(slot=card['slot'], hidden=int(not card['shown'])))
                if card['shown']:
                    item['card_id'] = card['card_id']
                    if 'round_count' in card['tokens']:
                        item['features']['uses'] = card['tokens']['round_count']
                entities.append(item)
    return snapshot({'phase': phase or row['phase'], 'global': state, 'entities': entities},
                    allow_unknown_phase=True, allow_nondecision_phase=True)


if __name__ == '__main__':
    mode = 'context'
    args = sys.argv[1:]
    if args and args[0] == '--model-input':
        mode, args = 'model', args[1:]
    if len(args) != 1:
        raise SystemExit('usage: python -m arena.protocol_input [--model-input] raw.jsonl')
    convert = context if mode == 'context' else model_input
    with open(args[0], encoding='utf-8-sig') as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                print(json.dumps(convert(json.loads(line))), flush=True)
            except (KeyError, TypeError, ValueError, AttributeError):
                raise SystemExit(f'invalid snapshot at line {index}') from None
