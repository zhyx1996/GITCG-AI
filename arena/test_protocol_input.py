import unittest
from arena.protocol_input import context, model_input


def duel(viewer, *, reveal_opponent_hand=False, current=1):
    hand = dict(guid=21, id=2101 if reveal_opponent_hand else 0,
                controller_id=2, is_show=reveal_opponent_hand,
                token_list=[dict(key=4, value=2)] if reveal_opponent_hand else [])
    cards = [
        dict(guid=11, id=1101, controller_id=1, is_show=True,
             token_list=[dict(key=1, value=9), dict(key=2, value=10),
                         dict(key=4, value=2), dict(key=14, value=1),
                         dict(key=30, value=3), dict(key=999, value=77)]),
        dict(guid=12, id=1102, controller_id=1, is_show=True, token_list=[]),
        dict(guid=13, id=1301, controller_id=1, is_show=True,
             token_list=[dict(key=6, value=2), dict(key=16, value=1)]),
        dict(guid=22, id=2201, controller_id=2, is_show=True,
             token_list=[dict(key=1, value=5), dict(key=2, value=8)]),
        hand,
    ]
    fields = [
        dict(controller_id=1, deck_card_num=25, dice_count=2, dice_side_list=[1, 8],
             hand_zone=dict(card_list=[11]), character_zone=dict(card_list=[12, 11]),
             on_stage_character_guid=11, assist_zone=dict(card_list=[13]),
             summon_zone=dict(card_list=[]), modify_zone_map={'11': dict(card_list=[13])}),
        dict(controller_id=2, deck_card_num=22, dice_count=3, dice_side_list=[2, 3, 4],
             is_passed=True, hand_zone=dict(card_list=[21]), character_zone=dict(card_list=[22]),
             on_stage_character_guid=22, assist_zone=dict(card_list=[]),
             summon_zone=dict(card_list=[]), modify_zone_map={}),
    ]
    return dict(schema='gcg-raw-v1', viewer=viewer,
                duel=dict(controller_id=viewer, round=3, phase=dict(phase_type=5),
                          cur_controller_id=current, field_list=fields, card_list=cards))


class ProtocolInput(unittest.TestCase):
    def test_context_keeps_every_client_field(self):
        row = context(duel(1))
        self.assertEqual(row['schema'], 'gcg-context-v1')
        self.assertEqual(row['phase'], 'action')
        self.assertTrue(row['own_turn'])
        character = row['self']['characters'][1]
        self.assertEqual(character['tokens']['999'], 77)
        self.assertEqual(character['tokens']['hp'], 9)
        self.assertEqual(character['tokens']['aura_dendro'], 1)
        self.assertEqual(character['attachments'][0]['card_id'], 1301)
        self.assertEqual(row['self']['dice'], [1, 8])
        self.assertEqual(row['opponent']['dice'], [2, 3, 4])
        self.assertNotIn('dice_face_counts', row['opponent'])
        self.assertEqual(row['self']['dice_face_counts']['dice_omni'], 1)
        self.assertEqual(row['opponent']['hand_count'], 1)

    def test_client_redaction_is_recorded_not_guessed(self):
        hidden, revealed = context(duel(1)), context(duel(1, reveal_opponent_hand=True))
        self.assertFalse(hidden['opponent']['hand'][0]['shown'])
        self.assertIsNone(hidden['opponent']['hand'][0]['card_id'])
        self.assertTrue(revealed['opponent']['hand'][0]['shown'])

    def test_model_input_ignores_opponent_hand_identity(self):
        hidden = model_input(duel(1))
        revealed = model_input(duel(1, reveal_opponent_hand=True))
        self.assertEqual(hidden, revealed)
        self.assertEqual(hidden['state'], dict(round=3, own_turn=True, opp_ended_round=True))
        own = [e for e in hidden['self'] if e['kind'] == 'character']
        self.assertEqual(own[1]['features']['hp'], 9)
        self.assertEqual(own[1]['features']['skirk_special_energy'], 3)
        self.assertEqual(own[1]['features']['active'], 1)
        self.assertEqual(own[0]['features']['active'], 0)
        self.assertEqual([e for e in hidden['self'] if e['kind'] == 'team'][0]['features']['dice_omni'], 1)
        opponent = hidden['opponent']
        self.assertEqual(opponent[0]['features']['dice_count'], 3)
        self.assertEqual(opponent[0]['features']['hand_count'], 1)
        self.assertNotIn('dice_cryo', opponent[0]['features'])
        self.assertFalse([e for e in opponent if e['kind'] == 'hand_card'])
        opponent_character = [e for e in opponent if e['kind'] == 'character'][0]
        self.assertEqual(opponent_character['features']['hp'], 5)
        self.assertEqual(opponent_character['card_id'], 2201)

    def test_model_input_never_trusts_opponent_dice_faces(self):
        raw = duel(1)
        raw['duel']['field_list'][1]['dice_side_list'] = [4, 5]
        captured = context(raw)
        visible = model_input(captured)
        self.assertEqual(captured['opponent']['dice'], [4, 5])
        opponent_team = visible['opponent'][0]
        self.assertEqual(opponent_team['features']['dice_count'], 3)
        self.assertFalse(any(key.startswith('dice_') and key != 'dice_count'
                             for key in opponent_team['features']))

    def test_both_perspectives(self):
        first, second = context(duel(1)), context(duel(2, current=1))
        self.assertEqual(first['self']['characters'][0]['card_id'], 1102)
        self.assertEqual(second['self']['characters'][0]['card_id'], 2201)
        self.assertEqual(second['self']['dice'], [2, 3, 4])
        self.assertFalse(second['own_turn'])
        self.assertTrue(first['own_turn'])

    def test_preserves_pregame_state_without_treating_it_as_action(self):
        raw = duel(1)
        raw['duel']['phase']['phase_type'] = 1
        visible = model_input(raw)
        self.assertEqual(visible['phase'], 'start')
        self.assertEqual(
            [item.get('card_id') for item in visible['self'] if item['kind'] == 'character'],
            [1102, 1101],
        )

    def test_invalid(self):
        for mutate in (lambda d: d.update(schema='x'),
                       lambda d: d.update(viewer=0),
                       lambda d: d['duel']['field_list'].append(dict(controller_id=3)),
                       lambda d: d['duel']['card_list'][1].update(guid=11)):
            bad = duel(1)
            mutate(bad)
            with self.assertRaises(ValueError):
                context(bad)
