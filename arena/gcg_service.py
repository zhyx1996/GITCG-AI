"""Headless local state service for decoded GCG JSONL. No packet or login access."""
import argparse
from copy import deepcopy
from collections import Counter
import json
import time
import hashlib
from pathlib import Path

from .gcg_live import _duel, _uint
from .protocol_input import context, model_input

ZONES = {2: 'hand_zone', 5: 'summon_zone', 7: 'assist_zone', 8: 'on_stage_zone'}
# GCGZoneType wire values (the protocol has gaps): deck 1, hand 2, character 3,
# modify 4, summon 5, assist 7, onstage 8, rule 9. Only zones we can store.
PHASES = {1: 'start', 2: 'draw', 3: 'choose_active', 4: 'dice', 5: 'action', 6: 'end',
          7: 'die', 8: 'fin', 9: 'pre_main', 10: 'reroll_dice', 11: 'switch_hands',
          12: 'discover'}
END_REASONS = {0: 'default', 1: 'die', 2: 'surrender', 3: 'disconnected', 4: 'round_limit',
               5: 'gm', 6: 'no_player', 7: 'give_up', 8: 'init_timeout', 9: 'effect', 10: 'expire_timeout'}
# The v7.3 generated proto keeps the obfuscated GCGZone names. These two
# messages share the same field names for the same zone kinds. Which name maps
# to which game zone has not been confirmed from the generated schema; keep the
# raw labels so a wrong name cannot corrupt a board.
ZONE_WIRE_NAMES = ('BENLPCKCKLL', 'BMOKPICFFJK', 'EGFAAHDKNND', 'EBCPLLCEDJB', 'DPDKMLHALOI')


class RoundDefeats:
    """Only count observed transitions, never infer the round of an old defeat."""
    def __init__(self):
        self.previous = {}
        self.current = None
        self.seats = set()

    def observe(self, d, cards):
        if d['round'] != self.current:
            self.seats.clear()
            # End-phase defeats belong to the preceding round. A snapshot
            # spanning a round boundary cannot establish a new defeat.
            self.previous.clear()
            self.current = d['round']
        for field in d['field_list']:
            seat = field['controller_id']
            for slot, guid in enumerate(field.get('character_zone', {}).get('card_list', [])):
                card = cards.get(guid, {})
                key = (seat, slot, card.get('id'))
                hp = next((t['value'] for t in card.get('token_list', []) if t['key']==1), None)
                if hp is not None:
                    if hp == 0 and self.previous.get(key, 0) > 0:
                        self.seats.add(seat)
                    self.previous[key] = hp
        viewer = d['controller_id']
        return [viewer in self.seats, 3-viewer in self.seats]


def sequence_evidence(row, previous):
    """Only exact challenge numbers explain a gap. A heartbeat may echo a counter."""
    end = row['server_seq']
    challenge, heartbeat = set(), set()
    notes = row.get('preceding_notifications')
    for pair in notes if isinstance(notes, list) else ():
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        cmd, seq = pair
        if type(seq) is not int or not previous < seq < end:
            continue
        if cmd == 8660:
            challenge.add(seq)
        elif cmd == 1904:
            heartbeat.add(seq)
    return dict(challenge=sorted(challenge), heartbeat=sorted(heartbeat),
                unresolved=max(0, end-previous-1-len(challenge)))


class Board:
    def __init__(self):
        self.raw = None
        self.attachments = {}

    def feed(self, row):
        if 'duel' in row:
            self.raw = _duel(row)
            d = self.raw['duel']
            self.seq = _uint(d.get('server_seq', 0))
            self.cards = {c['guid']: c for c in d['card_list']}
            self.fields = {f['controller_id']: f for f in d['field_list']}
            self.flags = set()
            self.skipped = 0
            self.winner = None
            self.defeats = RoundDefeats()
            self.last_roll_round = d['round']
            self.allowed_controllers = []
            self.cost_revision = None
            self.attachments = {}
            self.dice_slots = {}
            self.legend_used = {1: False, 2: False}
            self.round_skills = set()
            self.spent_switch = set()
            self.action_history = []
            self.skill_results = []
            self.ledger_played = {1: Counter(), 2: Counter()}
            self.ledger_tuned = {1: Counter(), 2: Counter()}
            self.ledger_discarded = {1: Counter(), 2: Counter()}
            # A player-view stream does not expose a discard reason distinct
            # from ordinary movement. Unknown is safer than false precision.
            self.ledger_discard_known = False
            # Ledger bookkeeping is keyed by card instance, not by the
            # repeated new_card/card_update notifications for the same GUID.
            self.ledger_seen_played_guids = set()
            self.ledger_seen_tuned_guids = set()
            # Hand removals and attachment updates can occur in the same
            # message pack.  Keep them pending until the complete pack has
            # been applied so an equipment card is not mistaken for a played
            # event card merely because it temporarily left the hand.
            self._pending_hand_leaves = []
            # A snapshot is the initial authoritative state. Older captures
            # omit dice slots entirely; keep count-only tracks rather than
            # pretending the empty list means a known set of real faces.
            self.dice_complete = {1: False, 2: False}
            for seat, field in self.fields.items():
                for owner, zone in field.get('modify_zone_map', {}).items():
                    if isinstance(zone, dict) and isinstance(zone.get('card_list'), list):
                        self.attachments[(seat, str(owner))] = list(zone['card_list'])
            for seat in self.fields:
                for zone in ZONES.values():
                    self.fields[seat].setdefault(zone, {'card_list': []})
            for seat, field in self.fields.items():
                # Full snapshots send real face values only for the viewer.
                # Opponent faces are unknown, never an empty list of real dice.
                faces = field.get('dice_side_list', [])
                own = seat == d.get('controller_id')
                self.dice_slots[seat] = list(faces) if own else []
                self.dice_complete[seat] = own
                # Keep the fixed-slot representation aligned with the public
                # side context from the first snapshot as well.
                field['dice_slots'] = list(self.dice_slots[seat])
                if own and len(faces) != int(field.get('dice_count', len(faces))):
                    self.flags.add('snapshot_dice_count_mismatch')
        else:
            if not self.raw:
                raise ValueError('snapshot required')
            seq = _uint(row['server_seq'])
            if seq <= self.seq:
                return None
            missing = sequence_evidence(row, self.seq)['unresolved']
            self.skipped += missing
            if missing:
                self.cost_revision = None
            self.seq = seq
            d = self.raw['duel']
            d['server_seq'] = seq
            for pack in row['msg_pack_list']:
                if (pack.get('action_type') == 5 and pack.get('controller_id') == self.raw['viewer']
                        and any(m.get('type') == 'select_on_stage' for m in pack['messages'])):
                    self.observe_switch()
                for msg in pack['messages']:
                    self.apply(d, msg)
            self._finalize_pending_plays()
            d['card_list'] = list(self.cards.values())

        # A message pack contains intermediate states. Publish only after the
        # whole pack (and therefore the entire row) has been applied.
        view = context(self.raw)
        for side in ('self', 'opponent'):
            for char in view[side]['characters']:
                tokens = char['tokens']
                if 'hp' not in tokens:
                    self.flags.add('missing_hp')
                for key in ('hp', 'energy'):
                    if key in tokens and tokens[key] > tokens.get('max_' + key, tokens[key]):
                        self.flags.add('inconsistent_' + key)
        state = dict(schema='gcg-board-v1', seq=self.seq, viewer=view['viewer'],
                     skipped_numbers=self.skipped, warnings=sorted(self.flags),
                     winner=self.winner, visible=model_input(view),
                     card_ledger=self.card_ledger_snapshot(), decision_ready=False)
        state['defeated_this_round'] = self.defeats.observe(d, self.cards)
        state['cost_revision'] = deepcopy(self.cost_revision)
        # Retain the original quote sequence for audits. Only neutral events
        # can carry it forward to the current board without a new quote.
        if self.cost_revision is not None:
            state['cost_verified_seq'] = self.seq
        state['payments'] = [dict(selected=list(m['selected']))
            for pack in row.get('msg_pack_list', []) for m in pack['messages']
            if m.get('type') == 'cost_dice' and m.get('controller_id') == view['viewer']
            and isinstance(m.get('selected'), list)]
        state['skill_limits'] = {str(g): deepcopy(c['skill_limits_list'])
            for g,c in self.cards.items() if c.get('controller_id') == view['viewer']
            and c.get('skill_limits_list')}
        return state

    def switch_sources(self):
        """Public per-round fast-switch effects, keyed by instance."""
        f = self.fields[self.raw['viewer']]
        for zone, kind, definition in (('character_zone','character',1203),
                                       ('assist_zone','support',322002),
                                       ('summon_zone','summon',116041)):
            for slot, guid in enumerate(f[zone]['card_list']):
                if self.cards.get(guid, {}).get('id') == definition:
                    yield guid, f'self/{kind}/{slot}'

    def observe_switch(self):
        f = self.fields[self.raw['viewer']]
        eligible = [g for g, ref in self.switch_sources() if g not in self.spent_switch
                    and ('/character/' not in ref or g == f.get('on_stage_character_guid'))]
        if not eligible:
            return
        # Active character passives resolve before team statuses.
        if self.cards[eligible[0]]['id'] == 1203:
            self.spent_switch.add(eligible[0])
            return
        others = list(f['on_stage_zone']['card_list'])
        for g in f['character_zone']['card_list']:
            others.extend(self.attachments.get((self.raw['viewer'],str(g)), []))
        if len(eligible) > 1 or any(self.cards.get(g, {}).get('id') in
                (303136, 303206, 302303, 115051, 115053, 115054, 115055, 115056) for g in others):
            self.flags.add('ambiguous_fast_switch')
            return
        self.spent_switch.add(eligible[0])

    def observe_skill(self, skill):
        # Re-summoning Solar Isotoma refreshes its once-per-round switch.
        if skill == 16042:
            for guid, _ in self.switch_sources():
                if self.cards[guid]['id'] == 116041:
                    self.spent_switch.discard(guid)
        self.round_skills.add(skill)

    def card_ledger_snapshot(self):
        """Return the model's cumulative card ledger for this player view.

        Counts are partial even for the viewer (e.g. a mid-game snapshot).
        Opponent identities enter only through a public play/move event. The
        initial deck is intentionally marked unknown because the initial
        card_id_list is a definition catalogue, not the player's deck.
        """
        # ``viewer`` is the protocol controller seat (1 or 2), not the
        # relative model side.  Keep the seat here; the snapshot uses ``own``
        # only as the lookup key for ledger_* and legend_used.
        viewer = self.raw.get('viewer') if isinstance(self.raw, dict) else None
        own = viewer if viewer in (1, 2) else None
        other = 3 - own if own else None
        if own is None:
            return dict(legend=[None, None], known=[False, False, False, False], cards=[])
        # Hand reveals include generated cards. Never infer starting composition.
        own_keys = set(self.ledger_played[own]) | set(self.ledger_tuned[own]) | set(self.ledger_discarded[own])
        cards = []
        for key in sorted(own_keys):
            cards.append([0, key, 0, self.ledger_played[own][key],
                          self.ledger_tuned[own][key], self.ledger_discarded[own][key]])
        for key, count in sorted(self.ledger_played[other].items()):
            cards.append([1, key, 0, count, 0, 0])
        return dict(
            legend=[bool(self.legend_used.get(own, False)),
                    bool(self.legend_used.get(other, False))],
            known=[False, False, False,
                   bool(self.ledger_discard_known)],
            cards=cards,
        )

    def _record_played(self, owner, guid):
        """Count one public play of a card instance, regardless of later zone copies."""
        if owner not in (1, 2) or guid in self.ledger_seen_played_guids:
            return
        card = self.cards.get(guid, {})
        card_id = _uint(card.get('id', 0))
        if not card_id or not card.get('is_show', False):
            return
        self.ledger_seen_played_guids.add(guid)
        self.ledger_played[owner][card_id] += 1

    def _record_tuned(self, owner, guid):
        if owner not in (1, 2) or owner != self.raw.get('viewer'):
            return
        if guid in self.ledger_seen_tuned_guids:
            return
        card = self.cards.get(guid, {})
        card_id = _uint(card.get('id', 0))
        if not card_id:
            self.flags.add('unknown_tuned_card')
            return
        self.ledger_seen_tuned_guids.add(guid)
        self.ledger_tuned[owner][card_id] += 1

    def _owner_for(self, guid, m, fallback=None):
        """Resolve a card owner conservatively, without guessing from seat order."""
        card = self.cards.get(guid)
        if isinstance(card, dict) and card.get('controller_id') in (1, 2):
            return card['controller_id']
        if fallback in (1, 2):
            return fallback
        for seat, field in self.fields.items():
            for name in ZONES.values():
                if guid in field.get(name, {}).get('card_list', []):
                    return seat
            for zone in field.get('modify_zone_map', {}).values():
                if isinstance(zone, dict) and guid in zone.get('card_list', []):
                    return seat
        return None

    def _log_action(self, action_type, **fields):
        entry = {'type': action_type, **fields}
        self.action_history.append(entry)
        return entry

    def apply(self, d, m):
        t = m['type']
        seat = m.get('controller_id')
        if t == 'cost_revise':
            if seat == self.raw['viewer']:
                costs = m.get('cost_revise')
                if isinstance(costs, dict):
                    costs = dict(costs)
                    for key, old in [('can_use_skill_id_list','FBKNLKEGPPD'),
                                     ('can_use_hand_card_id_list','JNAKHOPOBMM'),
                                     ('skill_costs','attack_cost_list')]:
                        if key not in costs and old in costs:
                            costs[key] = costs[old]
                self.cost_revision = (dict(seq=self.seq, **{
                    key: deepcopy(costs[key]) for key in (
                        'skill_costs', 'play_card_cost_list', 'switch_costs',
                        'select_on_stage_cost_list', 'is_can_attack',
                        'reboot_dice_side_list','can_use_skill_id_list',
                        'can_use_hand_card_id_list') if key in costs})
                    if isinstance(costs, dict) else None)
            return
        if t not in ('op_timer', 'phase_continue', 'client_perform'):
            self.cost_revision = None
        if t == 'new_card':
            c = m.get('card')
            if not isinstance(c, dict) or 'guid' not in c:
                self.flags.add('missing_card_snapshot')
                return
            guid = _uint(c['guid'])
            self.cards[guid] = dict(c)
            return
        if t == 'card_update':
            c = m.get('card')
            if not isinstance(c, dict) or 'guid' not in c:
                self.flags.add('missing_card_snapshot')
                return
            guid = _uint(c['guid'])
            previous = self.cards.get(guid)
            if previous is None:
                self.cards[guid] = dict(c)
                return
            # The captured card_update is not a lossless snapshot: an empty
            # placeholder (id=0, is_show=false, empty token/skill lists) is
            # emitted for a card leaving the hand or being replaced. Keep the
            # identity and state we already know from the full new_card or
            # earlier visible update; only explicit non-empty changes apply.
            # This is what keeps the 5-card mulligan hand at 5 and does not
            # erase public support/character identities when cards move.
            if c.get('id', 0) != 0:
                previous['id'] = c['id']
            if 'controller_id' in c and c['controller_id'] in (1, 2):
                previous['controller_id'] = c['controller_id']
            if c.get('is_show') is True:
                previous['is_show'] = True
            for field in ('token_list', 'skill_id_list', 'skill_limits_list'):
                if c.get(field):
                    previous[field] = c[field]
            return
        if t == 'token_change':
            c = self.cards.get(m['card_guid'])
            if not c:
                self.flags.add('missing_card')
                return
            k = m.get('token_type')
            tokens = c.setdefault('token_list', [])
            previous = next((x['value'] for x in tokens if x['key'] == k), None)
            if 'after_raw' not in m or 'before_raw' not in m:
                self.flags.add('partial_token_change')
                return
            if previous is not None and previous != m['before_raw']:
                self.flags.add('token_before_mismatch')
            tokens[:] = [x for x in tokens if x['key'] != k]
            after = m.get('after_raw')
            # A zero is an explicit exported value, not an absent token.
            # Characters, for example, keep energy and special-energy gauges
            # at zero; deleting them makes the model input lose the field.
            tokens.append(dict(key=k, value=after))
            return
        if t == 'phase_change':
            # Wire conversion in the sidecar already exposes logical phase
            # values. Older synthetic rows may only contain before/after.
            phase = d['phase']
            old = phase['phase_type']
            if 'after' in m and 'before' in m:
                before, after = m['before'], m['after']
            else:
                before, after = old, m.get('after')
            if before != old:
                self.flags.add('phase_mismatch')
            new = after
            phase['phase_type'] = new
            if 'allow_controller_list' in m:
                allowed = self._allowed_controllers(m['allow_controller_list'])
                self.allowed_controllers = allowed
                d['cur_controller_id'] = allowed[0] if len(allowed) == 1 else 0
            if new == 4 and old == 6:
                for side in self.fields.values():
                    side['is_passed'] = False
            if new == 4:
                self.last_roll_round = d['round']
            if new == 5:
                # A new action phase starts with the remaining dice state;
                # never carry an old "spent everything" marker.
                for side in self.fields.values():
                    side.pop('_dice_spent_all', None)
            return
        if t == 'duel_data_change':
            if m.get('round') and m['round'] > d['round']:
                self.round_skills.clear()
                self.spent_switch.clear()
                d['round'] = m['round']
                for side in self.fields.values():
                    side['is_passed'] = False
            return
        if t == 'update_controller':
            allowed = self._allowed_controllers(m.get('allow_controller_list', []))
            self.allowed_controllers = allowed
            d['cur_controller_id'] = allowed[0] if len(allowed) == 1 else 0
            return
        if t == 'select_on_stage':
            f = self.fields.get(seat)
            guid = m.get('card_guid')
            owner = self._owner_for(guid, m, seat)
            if f is not None:
                f['on_stage_character_guid'] = guid
            if owner in self.fields and owner != seat:
                # Some captured notifications use the actor's seat instead of
                # the selected card's owner.
                self.fields[owner]['on_stage_character_guid'] = guid
            return
        if t == 'select_on_stage_by_effect':
            # An effect (for example a talent skill) can switch the active
            # character. The selected card belongs to the controller's
            # character zone; this is not an ordinary paid Switch action.
            guid = m.get('card_guid')
            card = self.cards.get(guid)
            owner = m.get('controller_id')
            field = self.fields.get(owner)
            if (not isinstance(card, dict) or field is None
                    or card.get('controller_id') != owner
                    or guid not in field.get('character_zone', {}).get('card_list', [])):
                self.flags.add('invalid_effect_switch')
                return
            previous = field.get('on_stage_character_guid')
            field['on_stage_character_guid'] = guid
            self._log_action('select_on_stage_by_effect', controller_id=owner,
                             card_guid=guid, skill_id=m.get('skill_id'),
                             previous_card_guid=previous)
            return
        if t == 'pass':
            f = self.fields.get(seat)
            if f is not None:
                f['is_passed'] = True
            self._log_action('pass', controller_id=seat)
            return
        if t == 'game_over':
            winner = m.get('winner')
            self.winner = winner
            d['phase']['phase_type'] = 8
            self.end_reason = END_REASONS.get(m.get('reason'), 'unknown')
            self._log_action('game_over', winner=winner, reason=m.get('reason'))
            return
        if t == 'dice_roll':
            f = self.fields.get(seat)
            faces = m.get('dice') or []
            if f is None:
                self.flags.add('missing_controller')
                return
            if seat == self.raw['viewer']:
                self.dice_slots[seat] = [int(x) for x in faces if int(x) != 0]
                f['dice_slots'] = list(self.dice_slots[seat])
                f['dice_side_list'] = list(self.dice_slots[seat])
                self.dice_complete[seat] = True
                f['dice_count'] = len(self.dice_slots[seat])
            else:
                # Opponent dice faces are not delivered. A count is not a
                # license to fill in faces, even if the count is authoritative.
                self.dice_slots[seat] = []
                f['dice_slots'] = []
                f['dice_side_list'] = []
                self.dice_complete[seat] = False
                f['dice_count'] = int(m.get('dice_num', f.get('dice_count', 0)))
            return
        if t == 'dice_reroll':
            f = self.fields.get(seat)
            if f is None:
                self.flags.add('missing_controller')
                return
            if seat == self.raw['viewer']:
                faces = [int(x) for x in (m.get('dice') or [])]
                # Protocol field 8 carries every die's face in display order;
                # select_dice_index_list identifies the rerolled client slots.
                # Do not reorder by selected[]: it is a subset and is sorted in
                # a different order from the displayed dice list.
                self.dice_slots[seat] = faces
                f['dice_slots'] = list(faces)
                self.dice_complete[seat] = True
                f['dice_side_list'] = list(faces)
                f['dice_count'] = len(faces)
            else:
                self.dice_slots[seat] = []
                f['dice_slots'] = []
                self.dice_complete[seat] = False
                f['dice_side_list'] = []
            return
        if t == 'cost_dice':
            f = self.fields.get(seat)
            if f is None:
                self.flags.add('missing_controller')
                return
            selected = m.get('selected', [])
            if not isinstance(selected, list) or any(type(x) is not int or x < 0 for x in selected):
                self.flags.add('invalid_dice_slot')
                return
            if seat == self.raw['viewer']:
                slots = self.dice_slots.setdefault(seat, [])
                # This field is client slot numbers, not compact-array indices.
                actual = {index for index in selected if 0 <= index < len(slots)}
                if len(actual) != len(selected) or any(not slots[i] for i in selected if 0 <= i < len(slots)):
                    self.flags.add('dice_indices_unverified')
                for index in actual:
                    slots[index] = 0
                f['dice_side_list'] = [face for face in slots if face]
                f['dice_count'] = len(f['dice_side_list'])
                f['dice_slots'] = list(slots)
            else:
                # For the opponent only the count is known. The selected list
                # is absent in the normal player view; if it is present, the
                # count decrease is still enough and faces remain unknown.
                current = int(f.get('dice_count', 0))
                f['dice_count'] = max(0, current - len(selected)) if selected else current
                f['dice_side_list'] = []
                f['dice_slots'] = []
                self.dice_complete[seat] = False
            return
        if t == 'add_dice':
            self._apply_add_dice(m)
            return
        if t == 'modify_add':
            self._apply_modify_add(m)
            return
        if t == 'modify_remove':
            self._apply_modify_remove(m)
            return
        if t == 'use_legend':
            self._apply_use_legend(m)
            return
        if t == 'field_update':
            self._apply_field_update(m)
            return
        if t == 'skill_limits_change':
            for change in m.get('card_limits_change_list', []):
                guid = change.get('card_guid')
                card = self.cards.get(guid)
                if card is None:
                    self.flags.add('missing_skill_limit_card')
                    continue
                card['skill_limits_list'] = change.get('skill_limits_list', [])
            return
        if t == 'use_skill':
            self._log_action('use_skill', controller_id=self._owner_for(m.get('card_guid'), m),
                             card_guid=m.get('card_guid'), skill_id=m.get('skill_id'))
            return
        if t == 'use_skill_end':
            owner = self._owner_for(m.get('card_guid'), m)
            if owner == self.raw['viewer'] and m.get('skill_id'):
                self.observe_skill(m['skill_id'])
            self._log_action('use_skill_end', controller_id=owner,
                             card_guid=m.get('card_guid'), skill_id=m.get('skill_id'))
            return
        if t == 'skill_result':
            self.skill_results.append(dict(m))
            self._log_action('skill_result', skill_id=m.get('skill_id'),
                             before_hp=m.get('before_hp'), damage=m.get('damage'))
            return
        if t in ('move_card', 'add_cards', 'remove_cards'):
            self._apply_zone_change(m)
            return
        if t == 'char_die':
            c = self.cards.get(m.get('card_guid'))
            if c is not None:
                tokens = c.setdefault('token_list', [])
                tokens[:] = [x for x in tokens if x['key'] != 1]
                tokens.append(dict(key=1, value=0))
            return
        if t in ('op_timer', 'phase_continue', 'client_perform',
                 'reaction_begin', 'reaction_end', 'discover_end', 'duel_data_change'):
            return
        if t.startswith('partial_') or t == 'unknown':
            self.flags.add('partial_' + t)
            return
        # Keep a marker for events this reducer does not model yet, without
        # pretending they changed the board.
        self.flags.add('unsupported_' + t)

    def _apply_zone_change(self, m):
        t = m['type']
        guids = m.get('guids', [])
        if not isinstance(guids, list):
            self.flags.add('invalid_zone_move')
            return
        # The sidecar normalises MoveCard to logical source (`from`) and
        # destination (`to`). add_cards/remove_cards carry `zone` instead.
        target = m.get('to') if t == 'move_card' else m.get('zone')
        if t == 'move_card':
            source = m.get('from')
            if target not in (1, 2, *ZONES) or source not in (1, 2, *ZONES):
                self.flags.add('unknown_zone')
                return
        elif target not in (1, 2, *ZONES):
            self.flags.add('unknown_zone')
            return
        for raw_guid in guids:
            guid = _uint(raw_guid)
            owner = self._owner_for(guid, m, m.get('controller_id'))
            if owner not in self.fields:
                self.flags.add('missing_zone_owner')
                continue
            f = self.fields[owner]
            was_in_hand = guid in f.get('hand_zone', {}).get('card_list', [])
            source_zone = m.get('from') if t == 'move_card' else m.get('zone')
            # Only a shown card leaving this seat's hand for a public zone is
            # evidence of a play. Zone copies and repeated notifications for
            # one GUID are deduplicated by _record_played.
            if (t in ('remove_cards', 'move_card') and was_in_hand and
                    source_zone == 2 and m.get('reason') == 6):
                # Do not record immediately.  The same pack may add this GUID
                # to modify_zone_map afterwards, which means it was equipped.
                self._pending_hand_leaves.append((owner, guid))
            # Remove from all ordinary zones first. The authoritative source
            # may be omitted from a partial notification, so this is the only
            # safe way to keep counts single-valued.
            for name in ZONES.values():
                cards = f.setdefault(name, {'card_list': []})['card_list']
                if guid in cards:
                    cards.remove(guid)
            # Zone 1 has a count only. Generation/removal can bypass move_card.
            entering = t != 'remove_cards' and target == 1
            leaving = t != 'add_cards' and source_zone == 1
            if entering != leaving:
                count = f.get('deck_card_num', 0) + int(entering) - int(leaving)
                if count < 0:
                    self.flags.add('deck_count_underflow')
                f['deck_card_num'] = max(0, count)
            if t != 'remove_cards' and target in ZONES:
                cards = f[ZONES[target]]['card_list']
                position = m.get('pos')
                if isinstance(position, int) and 0 <= position <= len(cards):
                    cards.insert(position, guid)
                elif guid not in cards:
                    cards.append(guid)
            if t == 'remove_cards' and m.get('reason') == 5 and owner == self.raw.get('viewer'):
                if was_in_hand and source_zone == 2:
                    self._record_tuned(owner, guid)
            # GCGReason_EFFECT (1) is used for draws, mulligans, generation
            # and ordinary moves. It is not evidence of a discard. Keep the
            # discard channel explicitly unknown until a reliable notification
            # is observed; never put a guess into the training ledger.
        return

    def _finalize_pending_plays(self):
        """Classify hand removals after the entire message pack is applied.

        Equipment and character-attached cards are represented in
        ``modify_zone_map`` rather than a normal public zone.  They must stay
        out of the ordinary played-card ledger.  A card that is no longer in
        hand and is not attached is safe to count as a public play if its
        identity was shown by the client.
        """
        pending = self._pending_hand_leaves
        self._pending_hand_leaves = []
        seen = set()
        for owner, guid in pending:
            key = (owner, guid)
            if key in seen or guid in self.ledger_seen_played_guids:
                continue
            seen.add(key)
            field = self.fields.get(owner, {})
            attached = any(
                isinstance(zone, dict) and guid in zone.get('card_list', [])
                for zone in field.get('modify_zone_map', {}).values()
            )
            if attached:
                continue
            if guid in field.get('hand_zone', {}).get('card_list', []):
                continue
            self._record_played(owner, guid)

    def _apply_use_legend(self, m):
        controller = m.get('controller_id')
        if controller not in (1, 2):
            self.flags.add('missing_legend_controller')
            return
        # UseLegend is an action notification, not a card-visibility update.
        # The boolean at this wire field is not used to infer a hidden card.
        if m.get('PNDDMELCMDD'):
            self.legend_used[controller] = True
        elif 'PNDDMELCMDD' not in m:
            self.flags.add('partial_use_legend')

    # The following methods keep the earlier geometric attachment logic while
    # using the new conservative owner resolution.
    def _allowed_controllers(self, pairs):
        """Decode Uint32Pair(key=seat, value=1 allowed). Never infer a seat."""
        if not isinstance(pairs, list):
            self.flags.add('invalid_allow_list')
            return []
        result = []
        for pair in pairs:
            if not isinstance(pair, dict):
                self.flags.add('invalid_allow_list')
                return []
            key, value = _uint(pair.get('key', 0)), _uint(pair.get('value', 0))
            if key in (1, 2) and value == 1:
                result.append(key)
            elif key not in (1, 2) or value not in (0, 1):
                self.flags.add('invalid_allow_list')
        return sorted(set(result))

    def _apply_add_dice(self, m):
        """Apply the fixed-slot dice map without inventing opponent faces.

        Normal AddDice maps are sparse changes of slots. GM sends a complete
        reset in dice_map, with zero for empty slots. Opponent copies contain
        only change_count, so they update the count and never the face slots.
        """
        owner = self.raw['viewer']
        seat = m.get('controller_id')
        f = self.fields.get(seat)
        if f is None:
            self.flags.add('missing_controller')
            return
        if seat != owner:
            change = int(m.get('change_count', 0))
            f['dice_count'] = max(0, int(f.get('dice_count', 0)) + change)
            self.flags.add('dice_opponent_count_only')
            return
        before = m.get('before_dice_map')
        after = m.get('dice_map')
        if not isinstance(before, dict) or not isinstance(after, dict):
            self.flags.add('partial_add_dice')
            return
        slots = self.dice_slots.setdefault(seat, [])
        # The top-level AddDice has changed slots only in ordinary messages.
        # A full reset is recognised from change_count and reason GM? We do not
        # discard unspecified slots on normal packets: apply only sent slots.
        for raw_slot, raw_face in after.items():
            try:
                slot, face = int(raw_slot), int(raw_face)
            except (TypeError, ValueError):
                self.flags.add('invalid_dice_slot')
                return
            if slot < 0 or face not in range(0, 9):
                self.flags.add('invalid_dice_face')
                return
            while len(slots) <= slot:
                slots.append(0)
            slots[slot] = face
        # A GM/reset packet includes every changed slot before and after. A
        # normal packet may only mention dice actually changed. Zero is an
        # empty slot. Compact non-zero faces in fixed slot order for context.
        f['dice_slots'] = list(slots)
        f['dice_side_list'] = [face for face in slots if face]
        f['dice_count'] = len(f['dice_side_list'])
        # change_count is the count change of this event, not a total. The
        # authoritative total is recomputed from the fixed slots for our seat.

    def _apply_modify_add(self, m):
        owner_guid = m.get('owner_card_guid')
        if owner_guid not in self.cards:
            self.flags.add('missing_modify_owner')
            return
        guids = m.get('card_guid_list', [])
        if not isinstance(guids, list):
            self.flags.add('partial_modify_add')
            return
        controller = m.get('controller_id')
        owner = self.fields.get(controller, {}).get('modify_zone_map', {}).get(str(owner_guid), {}).get('card_list', [])
        # Modify adds do not themselves place cards into a normal field zone.
        # Rebuild both the per-owner modifier map and the reducer's index.
        if isinstance(owner, list):
            items = list(owner)
            pos = m.get('pos')
            for offset, guid in enumerate(guids):
                if guid not in self.cards:
                    self.flags.add('missing_attachment_card')
                    continue
                at = (int(pos) + offset) if isinstance(pos, int) else len(items)
                at = max(0, min(at, len(items)))
                if guid not in items:
                    items.insert(at, guid)
            field = self.fields.get(controller)
            if isinstance(field, dict):
                zones = field.setdefault('modify_zone_map', {})
                zones[str(owner_guid)] = {'card_list': items}
            self.attachments[(controller, str(owner_guid))] = items

    def _apply_modify_remove(self, m):
        owner_guid = m.get('owner_card_guid')
        if owner_guid not in self.cards:
            self.flags.add('missing_modify_owner')
            return
        guids = m.get('card_guid_list', [])
        if not isinstance(guids, list):
            self.flags.add('partial_modify_remove')
            return
        controller = m.get('controller_id')
        field = self.fields.get(controller)
        if not isinstance(field, dict):
            return
        zone = field.get('modify_zone_map', {}).get(str(owner_guid), {})
        if not isinstance(zone, dict) or not isinstance(zone.get('card_list'), list):
            self.flags.add('missing_modify_zone')
            return
        # Some modifier sends remove with an empty guids list to request the
        # owner's attachments be re-read from a later card/update event. It is
        # not evidence that a particular attachment was removed.
        if not guids:
            return
        items = list(zone['card_list'])
        for guid in guids:
            if guid in items:
                items.remove(guid)
        zone['card_list'] = items
        self.attachments[(controller, str(owner_guid))] = items

    def _apply_field_update(self, m):
        seat = m.get('controller_id')
        f = self.fields.get(seat)
        if f is None:
            self.flags.add('missing_controller')
            return
        for card in m.get('cards', []):
            if isinstance(card, dict) and 'guid' in card:
                self.cards[card['guid']] = card
        # Each zone is optional. An omitted or empty protobuf message is not a
        # request to clear the zone. Zone names come from the generated v7.3
        # schema; the wire-to-game meaning remains explicit until confirmed.
        for wire in ZONE_WIRE_NAMES:
            if wire not in m:
                continue
            value = m[wire]
            if not isinstance(value, dict) or not isinstance(value.get('card_list', []), list):
                self.flags.add('partial_field_update')
                continue
            f[wire] = value
            semantic = {
                'DPDKMLHALOI': 'character_zone',
                'BENLPCKCKLL': 'hand_zone',
                'BMOKPICFFJK': 'summon_zone',
                'EGFAAHDKNND': 'assist_zone',
                'EBCPLLCEDJB': 'on_stage_zone',
            }[wire]
            f[semantic] = value
        if 'modify_zone_map' in m:
            value = m['modify_zone_map']
            if isinstance(value, dict):
                for owner, zone in value.items():
                    if isinstance(zone, dict) and isinstance(zone.get('card_list', []), list):
                        self.attachments[(seat, str(owner))] = list(zone['card_list'])
                f['modify_zone_map'] = value
            else:
                self.flags.add('partial_field_update')
        if 'deck_card_num' in m:
            f['deck_card_num'] = _uint(m['deck_card_num'])


def publish(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def serve(source, output, once=False, poll=.2, stop=None):
    if source.resolve() in (output.resolve(), output.with_suffix('.tmp').resolve()):
        raise ValueError('separate input and output required')
    output.parent.mkdir(parents=True, exist_ok=True)
    board = Board()
    offset = count = errors = 0
    identity = None
    if not once and source.is_file():
        info = source.stat()
        identity, offset = info.st_ino, info.st_size
    waiting = dict(status='waiting', decision_ready=False)
    publish(output, waiting)
    while stop is None or not stop.is_set():
        try:
            with source.open('rb') as stream:
                info = source.stat()
                if identity != info.st_ino or info.st_size < offset:
                    offset, board, identity = 0, Board(), info.st_ino
                    publish(output, waiting)
                stream.seek(offset)
                for line in stream:
                    if not line.endswith(b'\n') and not once:
                        break
                    offset += len(line)
                    if not line.strip():
                        continue
                    if not once:
                        # Keep read times separate from model observations. Bind to
                        # exact bytes so a rotated log cannot inherit old times.
                        stamp = dict(end=offset, sha256=hashlib.sha256(line).hexdigest(),
                                     read_ms=time.time_ns() // 1_000_000)
                        try:
                            with source.with_suffix('.times.jsonl').open('a', encoding='utf8') as clock:
                                print(json.dumps(stamp), file=clock)
                        except OSError:
                            pass  # Timing is optional, never block state updates.
                    try:
                        state = board.feed(json.loads(line))
                    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                        board = Board()
                        errors += 1
                        state = dict(status='waiting_for_snapshot', error=type(exc).__name__,
                                     offset=offset, decision_ready=False)
                    if state:
                        publish(output, state)
                        count += int('visible' in state)
        except FileNotFoundError:
            if once:
                raise
            if identity is not None:
                publish(output, waiting)
                identity = None
        if once:
            return dict(states=count, errors=errors)
        time.sleep(poll)
    publish(output, waiting)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=Path('runs/gcg-service/latest.json'))
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    result = serve(args.source, args.output, args.once)
    if result:
        print(result)
        raise SystemExit(int(bool(result['errors'])))
