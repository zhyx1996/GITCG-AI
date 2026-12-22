"""Independent Piovium implementation of Open-Shen's default NPC priorities."""
from collections import Counter
from functools import lru_cache
import re

from agents.adapters import desc
from bridge import ELEMENTS


def element_id(cid):
    return cid // 100 % 10


@lru_cache(None)
def printed_skills(cid):
    # Only the public character definition, never the opponent RPC or a rollout.
    costs = re.findall(r' skill ((?:\d+\*\w+)(?:, \d+\*\w+)*)', desc(cid))
    return [dict((k.lower(), int(n)) for n,k in re.findall(r'(\d+)\*(\w+)', cost))
            for cost in costs]


def can_attack(character, team, payment):
    f = character['features']
    dice = {e: team['dice_'+e] - payment.get('payment_'+e, 0) for e in ELEMENTS}
    for cost in printed_skills(character['card_id']):
        if cost.get('energy', 0) > f['energy']:
            continue
        if cost.keys() - set(ELEMENTS) - {'void', 'energy'}:
            continue
        needed = sum(cost.get(e, 0) for e in ELEMENTS)
        missing = sum(max(0, cost.get(e, 0) - dice[e]) for e in ELEMENTS[:-1])
        if missing <= dice['omni'] and needed + cost.get('void', 0) <= sum(dice.values()):
            return True
    return False


class OpenShen:
    def __init__(self):
        self.tuned_round = None

    @staticmethod
    def redraw(hand):
        counts = Counter()
        removed = []
        for c in hand:
            counts[c.definition_id] += 1
            if counts[c.definition_id] > 1:
                removed.append(c.id)
        return removed

    @staticmethod
    def active(player, candidates):
        dice = Counter(player.dice)
        return max((c for c in player.character if c.id in candidates),
                   key=lambda c: c.health + dice[element_id(c.definition_id)] + dice[8]).id

    @staticmethod
    def reroll(player):
        keep = {8} | {element_id(c.definition_id) for c in player.character if not c.defeated}
        return [d for d in player.dice if d not in keep]

    def choose(self, row):
        turn = row['global']['round']
        refs = {e['ref']: e for e in row['entities'] if e['side'] == 'self'}
        plans = []
        for i, move in enumerate(row['legal_actions']):
            f, verb = move['features'], move['verb']
            # Ties follow the default tree's generator order, then candidate order.
            if verb == 'use_skill':
                score, order = 20 + 10*(f['elemental_cost'] + f['energy_cost']), 0
            elif verb == 'play_card':
                score, order = 30, 1
            elif verb == 'switch':
                target = move['target']
                frozen = any(k.startswith(target+'/') and desc(e['card_id']).startswith('冻结 ')
                             for k,e in refs.items())
                if frozen or not can_attack(refs[target], refs['self']['features'], f):
                    continue
                score, order = 0, 2
            elif verb == 'tune' and self.tuned_round != turn:
                score, order = -10, 3
            elif verb == 'end_round':
                score, order = -20, 4
            else:
                continue
            plans.append((-score, order, i))
        i = min(plans)[2]
        verb = row['legal_actions'][i]['verb']
        if verb == 'tune':
            self.tuned_round = turn
        return i, 'openshen/'+verb
