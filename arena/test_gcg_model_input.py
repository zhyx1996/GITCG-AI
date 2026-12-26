import json
import unittest
from pathlib import Path

from arena.gcg_model_input import board_state_to_row, context_to_row
from arena.gcg_service import Board
from arena.protocol_input import context
from arena.test_protocol_input import duel


class GcgModelInputTest(unittest.TestCase):
    def test_generated_cards_and_deck_count(self):
        b = Board()
        b.feed(duel(1))

        def feed(seq, *updates):
            state = b.feed(dict(server_seq=seq, msg_pack_list=[dict(messages=updates)]))
            row = board_state_to_row(state)
            self.assertFalse(row['card_ledger']['known'][0])
            self.assertEqual(row['card_ledger']['cards'], [])
            return next(e['features']['deck_count'] for e in row['entities']
                        if e['side'] == 'self' and e['kind'] == 'team')

        for guid in (31, 32):
            b.cards[guid] = dict(guid=guid, id=322004, controller_id=1,
                                 is_show=True, token_list=[])
        add = dict(type='add_cards', controller_id=1, zone=1, guids=[31, 32])
        draw = {'type': 'move_card', 'controller_id': 1, 'from': 1, 'to': 2, 'guids': [31]}
        self.assertEqual(feed(1, add, draw), 26)
        self.assertEqual(feed(2, dict(add, type='remove_cards', guids=[32])), 25)
        self.assertEqual(feed(3, {**draw, 'from': 2, 'to': 1}), 26)

    def test_discover_maps_to_choice(self):
        raw = duel(1)
        raw['duel']['phase']['phase_type'] = 12
        self.assertEqual(context_to_row(context(raw))['phase'], 'choice')

    def test_visible_projection_keeps_own_dice_and_hides_opponent_faces(self):
        raw = duel(1)
        ctx = context(raw)
        row = context_to_row(ctx)
        own_team = next(x for x in row['entities']
                        if x['side'] == 'self' and x['kind'] == 'team')
        opp_team = next(x for x in row['entities']
                        if x['side'] == 'opponent' and x['kind'] == 'team')
        self.assertIn('dice_cryo', own_team['features'])
        self.assertNotIn('dice_cryo', opp_team['features'])
        self.assertEqual(opp_team['features']['dice_count'], 3)

    def test_own_hand_card_identity_reaches_model_row(self):
        raw = duel(1)
        row = context_to_row(context(raw))
        hand = [item for item in row['entities']
                if item['side'] == 'self' and item['kind'] == 'hand_card']
        self.assertEqual(hand[0]['card_id'], 1101)

    def test_board_state_to_row_and_real_replay(self):
        replay = Path('runs/gcg-service/replay-r3.jsonl')
        if not replay.exists():
            self.skipTest('real replay is not present')
        board = Board()
        states = []
        for line in replay.read_text(encoding='utf-8').splitlines():
            state = board.feed(json.loads(line))
            if state:
                states.append(state)
                row = board_state_to_row(state)
                self.assertIn(row['phase'], {
                    'mulligan', 'choose_active', 'roll', 'action',
                    'end', 'forced_switch', 'choice'
                })
                self.assertTrue(all(r['owner'] in {'self', 'opponent'}
                                    for r in row.get('resources', [])))
        self.assertEqual(len(states), 99)
        self.assertEqual(states[-1]['winner'], 1)
        own_team = states[-1]['visible']['self'][0]
        opp_team = states[-1]['visible']['opponent'][0]
        self.assertEqual(own_team['features']['dice_count'], 8)
        self.assertEqual(opp_team['features']['hand_count'], 10)
        # A player-view model row never contains opponent hand identities or
        # opponent die faces, even though the capture context retains them.
        final_row = board_state_to_row(states[-1])
        self.assertFalse(any(e['kind'] == 'hand_card' for e in final_row['entities']
                             if e['side'] == 'opponent'))
        opp = [e for e in final_row['entities'] if e['side'] == 'opponent'
               and e['kind'] == 'team'][0]
        self.assertFalse(any(k.startswith('dice_') and k != 'dice_count'
                             for k in opp['features']))

    def test_equipment_leave_is_not_played_but_event_is(self):
        board = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        start['duel']['card_list'].append(
            dict(guid=31, id=312010, controller_id=1, is_show=True,
                 token_list=[]))
        start['duel']['field_list'][0]['hand_zone']['card_list'].append(31)
        start['duel']['field_list'][0]['modify_zone_map'] = {'11': {'card_list': []}}
        board.feed(start)
        board.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='remove_cards', controller_id=1, zone=2,
                 reason=6, guids=[31]),
            dict(type='modify_add', controller_id=1, owner_card_guid=11,
                 card_guid_list=[31], pos=0),
        ])]))
        self.assertEqual(board.ledger_played[1], {})
        self.assertEqual(board.attachments[(1, '11')], [31])

        board.cards[32] = dict(guid=32, id=322004, controller_id=1,
                               is_show=True, token_list=[])
        board.fields[1]['hand_zone']['card_list'].append(32)
        board.feed(dict(server_seq=3, msg_pack_list=[dict(messages=[
            dict(type='remove_cards', controller_id=1, zone=2,
                 reason=6, guids=[32]),
            dict(type='add_cards', controller_id=1, zone=5,
                 reason=6, guids=[32]),
        ])]))
        self.assertEqual(board.ledger_played[1][322004], 1)

    def test_dice_slots_follow_visible_faces(self):
        board = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        board.feed(start)
        board.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='dice_roll', controller_id=1, dice=[8, 3, 7]),
        ])]))
        self.assertEqual(board.fields[1]['dice_slots'], [8, 3, 7])
        board.feed(dict(server_seq=3, msg_pack_list=[dict(messages=[
            dict(type='cost_dice', controller_id=1, selected=[1]),
        ])]))
        self.assertEqual(board.fields[1]['dice_slots'], [8, 0, 7])


if __name__ == '__main__':
    unittest.main()
