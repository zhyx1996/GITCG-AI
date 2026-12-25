"""Headless local state service for decoded GCG JSONL. No packet or login access."""
import argparse
import json
import time
from pathlib import Path

from .gcg_live import _duel, _uint
from .protocol_input import context, model_input

ZONES = {2: 'hand_zone', 5: 'summon_zone', 7: 'assist_zone', 8: 'on_stage_zone'}
# GCGZoneType wire values (the protocol has gaps): deck 1, hand 2, character 3,
# modify 4, summon 5, assist 7, onstage 8, rule 9. Only zones we can store.
ZONE_FIELDS = {2: 'hand_zone', 5: 'summon_zone', 7: 'assist_zone', 8: 'on_stage_zone'}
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
            self.last_roll_round = d['round']
            self.allowed_controllers = []
            self.attachments = {}
            self.dice_slots = {}
            for seat, field in self.fields.items():
                for owner, zone in field.get('modify_zone_map', {}).items():
                    if isinstance(zone, dict) and isinstance(zone.get('card_list'), list):
                        self.attachments[(seat, str(owner))] = list(zone['card_list'])
                # Full snapshots send real face values only for the viewer.
                # Opponent faces are unknown, never an empty list of real dice.
                faces = field.get('dice_side_list', [])
                self.dice_slots[seat] = list(faces) if seat == d.get('controller_id') else []
                if seat == d.get('controller_id') and len(faces) != int(field.get('dice_count', len(faces))):
                    self.flags.add('snapshot_dice_count_mismatch')
        else:
            if not self.raw:
                raise ValueError('snapshot required')
            seq = _uint(row['server_seq'])
            if seq <= self.seq:
                return None
            self.skipped += seq - self.seq - 1
            self.seq = seq
            d = self.raw['duel']
            d['server_seq'] = seq
            for pack in row['msg_pack_list']:
                for msg in pack['messages']:
                    self.apply(d, msg)
            d['card_list'] = list(self.cards.values())
        view = context(self.raw)
        for side in ('self', 'opponent'):
            for char in view[side]['characters']:
                tokens = char['tokens']
                if 'hp' not in tokens:
                    self.flags.add('missing_hp')
                for key in ('hp', 'energy'):
                    if key in tokens and tokens[key] > tokens.get('max_' + key, tokens[key]):
                        self.flags.add('inconsistent_' + key)
        return dict(schema='gcg-board-v1', seq=self.seq, viewer=view['viewer'],
                    skipped_numbers=self.skipped, warnings=sorted(self.flags),
                    winner=self.winner, visible=model_input(view), decision_ready=False)

    def apply(self, d, m):
        t = m['type']
        seat = m.get('controller_id')
        f = self.fields.get(seat)
        if t in ('new_card', 'card_update'):
            c = m['card']
            self.cards[c['guid']] = c
        elif t == 'token_change':
            c = self.cards.get(m['card_guid'])
            if not c:
                self.flags.add('missing_card')
                return
            k = m['token_type']
            tokens = c.setdefault('token_list', [])
            tokens[:] = [x for x in tokens if x['key'] != k]
            if 'after_raw' not in m or 'before_raw' not in m:
                self.flags.add('partial_token_change')
                return
            previous = next((x['value'] for x in tokens if x['key'] == k), None)
            if previous is not None and previous != m['before_raw']:
                self.flags.add('token_before_mismatch')
            tokens[:] = [x for x in tokens if x['key'] != k]
            tokens.append(dict(key=k, value=m['after_raw']))
        elif t == 'phase_change':
            # In this export the transition 1 -> 2 is labelled after=1,before=2.
            phase = d['phase']
            old = phase['phase_type']
            new = m['before'] if m['after'] == old else m['after']
            if old not in (m['before'], m['after']):
                self.flags.add('phase_mismatch')
            phase['phase_type'] = new
            if 'allow_controller_list' in m:
                allowed = self._allowed_controllers(m['allow_controller_list'])
                self.allowed_controllers = allowed
                # Two allowed seats or an empty list means the protocol does
                # not identify one decision owner. Clear any stale owner.
                d['cur_controller_id'] = allowed[0] if len(allowed) == 1 else 0
            if new == 4 and old == 6:
                if d['round'] == self.last_roll_round:
                    d['round'] += 1
                for side in self.fields.values():
                    side['is_passed'] = False
            if new == 4:
                self.last_roll_round = d['round']
        elif t == 'duel_data_change' and m.get('round'):
            if m['round'] > d['round']:
                for side in self.fields.values():
                    side['is_passed'] = False
            d['round'] = m['round']
        elif t == 'update_controller':
            allowed = self._allowed_controllers(m.get('allow_controller_list', []))
            self.allowed_controllers = allowed
            # An empty allowed list means no seat may act now. Do not invent
            # a player or use the removed controller_id field.
            d['cur_controller_id'] = allowed[0] if len(allowed) == 1 else 0
        elif t == 'select_on_stage':
            f['on_stage_character_guid'] = m['card_guid']
        elif t == 'pass':
            f['is_passed'] = True
        elif t == 'game_over':
            self.winner = m['winner']
            d['phase']['phase_type'] = 8
            self.end_reason = END_REASONS.get(m.get('reason'), 'unknown')
        elif t in ('dice_roll', 'dice_reroll'):
            faces = m.get('dice', [])
            if seat == self.raw['viewer']:
                self.dice_slots[seat] = list(faces)
                f['dice_side_list'] = list(faces)
            else:
                # Opponent dice faces are not sent by the client. Keep only the
                # count; arrays on the opponent are never inferred from count.
                self.dice_slots[seat] = []
                f['dice_side_list'] = []
            if t == 'dice_roll':
                f['dice_count'] = m.get('dice_num', len(faces))
            elif seat == self.raw['viewer']:
                f['dice_count'] = len(faces)
        elif t == 'cost_dice':
            indices = set(m.get('selected', []))
            if seat == self.raw['viewer']:
                slots = self.dice_slots.setdefault(seat, list(f.get('dice_side_list', [])))
                if not indices.issubset(range(len(slots))):
                    self.flags.add('dice_indices_unverified')
                for index in indices:
                    if 0 <= index < len(slots):
                        slots[index] = 0
                f['dice_side_list'] = [face for face in slots if face]
                f['dice_count'] = len(f['dice_side_list'])
            else:
                f['dice_count'] = max(0, int(f.get('dice_count', 0)) - len(indices))
        elif t == 'add_dice':
            self._apply_add_dice(m)
        elif t == 'modify_add':
            self._apply_modify_add(m)
        elif t == 'modify_remove':
            self._apply_modify_remove(m)
        elif t == 'use_legend':
            self._apply_use_legend(m)
        elif t == 'field_update':
            self._apply_field_update(m)
        elif t in ('move_card', 'add_cards', 'remove_cards'):
            for guid in m['guids']:
                # Zone 2 on removal can refer to a card already in hand.
                for name in ZONES.values():
                    cards = f.setdefault(name, {'card_list': []})['card_list']
                    if guid in cards:
                        cards.remove(guid)
                target = m['to'] if t == 'move_card' else m.get('zone')
                if t == 'move_card':
                    # Zone 1 is the deck and zone 2 is the hand. Drawing a
                    # card therefore decreases the remaining deck count.
                    f['deck_card_num'] += int(target == 1) - int(m['from'] == 1)
                if t != 'remove_cards' and target in ZONES:
                    f[ZONES[target]]['card_list'].append(guid)
                elif target not in (1, 2) and target not in ZONES:
                    self.flags.add('unknown_zone')
        elif t == 'char_die' and m['card_guid'] in self.cards:
            tokens = self.cards[m['card_guid']].setdefault('token_list', [])
            tokens[:] = [x for x in tokens if x['key'] != 1]
            tokens.append(dict(key=1, value=0))
        elif t == 'unknown':
            self.flags.add('partial_' + t)
        elif t not in ('op_timer','phase_continue','client_perform','use_skill',
                       'use_skill_end','skill_result','cost_revise','reaction_begin',
                       'reaction_end','discover_end','duel_data_change'):
            self.flags.add('unsupported_event')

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

    def _apply_use_legend(self, m):
        # The event only reports the legend action. The card's visibility is
        # owned by authoritative card_update/new_card events; do not set
        # is_show from the action, whose boolean meaning is not yet identified.
        controller = m.get('controller_id')
        if controller not in (1, 2):
            self.flags.add('missing_legend_controller')
        if 'PNDDMELCMDD' not in m:
            self.flags.add('partial_use_legend')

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
