"""Offline projection of trusted Piovium player-view rows. Missing fields stay absent."""
import math

ELEMENTS = 'cryo hydro pyro electro anemo geo dendro'.split()
DICE = ELEMENTS + ['omni']
PUBLIC = {
    'team': 'deck_count summon_count support_count status_count dice_count hand_count'.split(),
    'character': 'slot hp max_hp energy max_energy active alive status_count equipment_count aura_count'.split()
                 + ['aura_' + e for e in ELEMENTS]
                 + 'special_energy max_special_energy skirk_special_energy max_skirk_special_energy'.split(),
    'support': ['slot', 'uses'], 'status': ['slot', 'uses'],
    'equipment': ['slot', 'uses'], 'summon': ['slot', 'uses'],
}


def numbers(data, keys):
    result = {}
    for key in keys:
        if key in data:
            value = data[key]
            if type(value) not in (int, float, bool) or not math.isfinite(value):
                raise ValueError(key)
            result[key] = value
    return result


def snapshot(row, *, allow_unknown_phase=False, allow_nondecision_phase=False):
    """Input must already be relative to the acting seat. Never accept spectator dumps."""
    phases = ('action', 'choose_active', 'reroll_dice', 'switch_hands', 'select_card')
    if allow_nondecision_phase:
        phases += ('start', 'draw', 'dice', 'end', 'die', 'fin', 'pre_main')
    if allow_unknown_phase:
        phases += (None,)
    if 'player' in row or row['phase'] not in phases:
        raise ValueError('expected player decision')
    sides = {'self': [], 'opponent': []}
    for entity in row['entities']:
        side, kind = entity['side'], entity['kind']
        if side not in sides:
            raise ValueError('unknown seat')
        fields = PUBLIC.get(kind)
        if side == 'self' and kind == 'hand_card':
            fields = ['slot', 'cost']
        if fields is None:
            continue
        if side == 'self' and kind == 'team':
            fields = fields + ['dice_' + e for e in DICE]
        item = dict(kind=kind, features=numbers(entity['features'], fields))
        if kind != 'team':
            item.update(numbers(entity, ['card_id']))
        sides[side].append(item)
    if any(sum(e['kind'] == 'team' for e in team) != 1 for team in sides.values()):
        raise ValueError('expected both teams')
    return dict(schema='visible-v1', phase=row['phase'],
                state=numbers(row['global'], ['round', 'own_turn', 'opp_ended_round']), **sides)
