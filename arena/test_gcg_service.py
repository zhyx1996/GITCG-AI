import json
import tempfile
import unittest
from pathlib import Path

from arena.gcg_service import Board, serve
from arena.test_protocol_input import duel


class ServiceTest(unittest.TestCase):
    def test_only_neutral_messages_can_carry_price_forward(self):
        b = Board()
        b.feed(duel(1))
        own = dict(type="cost_revise", controller_id=1, cost_revise=dict(
            skill_costs=[dict(skill_id=14071, cost_list=[])]))

        def feed(seq, *messages):
            return b.feed(dict(server_seq=seq, msg_pack_list=[dict(messages=messages)]))

        self.assertEqual(feed(1, own)["cost_verified_seq"], 1)
        for seq, kind in enumerate(("op_timer", "phase_continue", "client_perform"), 2):
            out = feed(seq, dict(type=kind))
            self.assertEqual(out["cost_revision"]["seq"], 1)
            self.assertEqual(out["cost_verified_seq"], seq)
        token = dict(type="token_change", card_guid=11, token_type=1, before_raw=9, after_raw=8)
        self.assertIsNone(feed(5, token)["cost_revision"])
        self.assertNotIn("cost_verified_seq", feed(6, dict(type="op_timer")))
        self.assertIsNone(feed(7, own, dict(type="pass", controller_id=2))["cost_revision"])
        self.assertEqual(feed(8, own)["cost_verified_seq"], 8)
        self.assertIsNone(feed(10, dict(type="op_timer"))["cost_revision"])

    def test_end_phase_defeat_not_carried_into_next_round(self):
        b = Board()
        b.feed(duel(1))
        messages = [dict(type='token_change',card_guid=11,token_type=1,before_raw=9,after_raw=0),
                    dict(type='duel_data_change',round=4)]
        state = b.feed(dict(server_seq=1,msg_pack_list=[dict(messages=messages)]))
        self.assertEqual(state['defeated_this_round'], [False,False])

    def test_public_fast_switch_consumption_and_refresh(self):
        b = Board()
        b.feed(duel(1))
        b.cards[11]['id'] = 1203
        b.cards[40] = dict(id=116041)
        b.fields[1]['summon_zone']['card_list'] = [40]
        b.observe_switch()
        self.assertEqual(b.spent_switch,{11})
        b.observe_switch()
        self.assertEqual(b.spent_switch,{11,40})
        b.observe_skill(16042)
        self.assertEqual(b.spent_switch,{11})
        b.apply(b.raw['duel'],dict(type='duel_data_change',round=4))
        self.assertFalse(b.spent_switch)

    def test_round_defeat_and_zero_hp(self):
        b = Board()
        b.feed(duel(1))
        def feed(seq, msg):
            return b.feed(dict(server_seq=seq, msg_pack_list=[dict(messages=[msg])]))
        s = feed(1, dict(type='token_change', card_guid=11, token_type=1,
                         before_raw=9, after_raw=0))
        self.assertEqual(s['defeated_this_round'], [True, False])
        self.assertIn(dict(key=1, value=0), b.cards[11]['token_list'])
        s = feed(2, dict(type='duel_data_change', round=4))
        self.assertEqual(s['defeated_this_round'], [False, False])

    def test_viewer_costs(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        def feed(seq, *messages):
            return b.feed(dict(server_seq=seq, msg_pack_list=[dict(messages=messages)]))
        own = dict(type='cost_revise', controller_id=1,
                   cost_revise=dict(skill_costs=[dict(skill_id=14071)]))
        other = dict(type='cost_revise', controller_id=2,
                     cost_revise=dict(play_card_cost_list=[dict(card_id=999)]))
        out = feed(2, own, other)
        self.assertEqual(out['cost_revision'], dict(seq=2, **own['cost_revise']))
        self.assertNotIn('cost_revision', out['visible'])
        out = feed(3, dict(type='cost_dice', controller_id=1, selected=[0]))
        self.assertIsNone(out['cost_revision'])
        self.assertEqual(out['payments'], [dict(selected=[0])])
        self.assertIsNone(feed(4, own, dict(own, cost_revise=None))['cost_revision'])

    def test_second_viewer_after_reroll(self):
        b = Board()
        start = duel(2, reveal_opponent_hand=True)
        start['duel']['server_seq'] = 64
        b.feed(start)
        b.ledger_played[1][330013] += 1
        b.ledger_played[2][321005] += 1
        cards = b.card_ledger_snapshot()['cards']
        self.assertIn([1, 330013, 0, 1, 0, 0], cards)
        self.assertIn([0, 321005, 0, 1, 0, 0], cards)
        b.feed(dict(server_seq=65, msg_pack_list=[dict(messages=[
            dict(type='update_controller', allow_controller_list=[
                dict(key=1, value=1), dict(key=2, value=0)]),
            dict(type='dice_reroll', controller_id=2, dice=[], selected=[])
        ])]))
        self.assertEqual(b.allowed_controllers, [1])
        end = b.feed(dict(server_seq=66, msg_pack_list=[dict(messages=[
            dict(type='game_over', winner=1, reason=1)])]))
        self.assertEqual((end['viewer'], end['winner']), (2, 1))
        self.assertFalse(end['decision_ready'])

    def test_sequence(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        msg = dict(server_seq=3, msg_pack_list=[dict(messages=[
            dict(type='pass', controller_id=2),
            dict(type='game_over', winner=1)])])
        out = b.feed(msg)
        self.assertTrue(out['visible']['state']['opp_ended_round'])
        self.assertEqual(out['skipped_numbers'], 1)
        self.assertIsNone(b.feed(msg))
        self.assertFalse(out['decision_ready'])
        self.assertEqual(out['winner'], 1)
        self.assertFalse(any(x['kind']=='hand_card' for x in out['visible']['opponent']))

    def test_recover(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'stream'
            output = path.with_suffix('.json')
            path.write_bytes(b'invalid\n' + json.dumps(duel(1)).encode())
            self.assertEqual(serve(path, output, True), dict(states=1, errors=1))
            self.assertEqual(json.loads(output.read_bytes())['viewer'], 1)

    def test_unknown_hp_and_death(self):
        from arena.gcg_compare import compare
        path = 'visible.self.2.features.alive'
        msg = dict(server_seq=1, msg_pack_list=[dict(messages=[
            dict(type='char_die', card_guid=12),
            dict(type='duel_data_change', round=4),
            dict(type='phase_change', before=5, after=6),
            dict(type='phase_change', before=6, after=4)])])
        results = compare([duel(1), msg], {'1': {path: 0}, '2': {
            path: 0, 'visible.state.round': 4, 'visible.state.opp_ended_round': True}})
        self.assertEqual([r['result'] for r in results], ['missing','match','match','mismatch'])

    def test_token_change_uses_wire_before_and_after(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        b.cards[11]['token_list'] = [{'key': 1, 'value': 9}]
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='token_change', card_guid=11, token_type=1,
                 before_raw=9, after_raw=7),
        ])]))
        self.assertEqual(next(x['value'] for x in b.cards[11]['token_list'] if x['key'] == 1), 7)
        self.assertNotIn('partial_token_change', out['warnings'])

    def test_zero_energy_remains_explicit_in_visible_character(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='token_change', card_guid=11, token_type=4,
                 before_raw=2, after_raw=0),
        ])]))
        self.assertIn(dict(key=4, value=0), b.cards[11]['token_list'])
        character = next(item for item in out['visible']['self']
                         if item['kind'] == 'character' and item.get('card_id') == 1101)
        self.assertEqual(character['features']['energy'], 0)
        self.assertNotIn('token_before_mismatch', out['warnings'])

    def test_effect_switch_updates_active_and_records_triggering_skill(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(controller_id=1, messages=[
            dict(type='select_on_stage_by_effect', controller_id=1,
                 card_guid=12, skill_id=1140311),
        ])]))
        self.assertEqual(b.fields[1]['on_stage_character_guid'], 12)
        self.assertEqual(b.action_history[-1], dict(
            type='select_on_stage_by_effect', controller_id=1, card_guid=12,
            skill_id=1140311, previous_card_guid=11))
        active = [item['card_id'] for item in out['visible']['self']
                  if item['kind'] == 'character' and item['features']['active']]
        self.assertEqual(active, [1102])
        self.assertNotIn('unsupported_select_on_stage_by_effect', out['warnings'])
        self.assertNotIn('invalid_effect_switch', out['warnings'])

    def test_effect_switch_rejects_non_character_card(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='select_on_stage_by_effect', controller_id=1,
                 card_guid=13, skill_id=1140311),
        ])]))
        self.assertEqual(b.fields[1]['on_stage_character_guid'], 11)
        self.assertTrue(b.action_history == [])
        self.assertIn('invalid_effect_switch', out['warnings'])

    def test_field_update_populates_semantic_zone_aliases(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='field_update', controller_id=1,
                 DPDKMLHALOI={'card_list': [12]},
                 BENLPCKCKLL={'card_list': [11]}),
        ])]))
        self.assertEqual(b.fields[1]['character_zone']['card_list'], [12])
        self.assertEqual(b.fields[1]['hand_zone']['card_list'], [11])
        self.assertEqual(out['visible']['state']['round'], 3)

    def test_phase_change_clears_stale_controller_when_both_seats_allowed(self):
        b = Board()
        start = duel(1)
        start['duel']['server_seq'] = 1
        b.feed(start)
        out = b.feed(dict(server_seq=2, msg_pack_list=[dict(messages=[
            dict(type='phase_change', before=5, after=4,
                 allow_controller_list=[{'key': 1, 'value': 1}, {'key': 2, 'value': 1}]),
        ])]))
        self.assertNotIn('own_turn', out['visible']['state'])

    def test_stop_timeout_never_kills(self):
        from unittest.mock import patch
        from arena import gcg_capture_service as control
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'latest.json'
            control._write_service_record(output, {'pid': 999})
            with patch.object(control, 'pid_running', return_value=True), patch.object(
                    control.subprocess, 'run') as run, patch.object(control.os, 'kill') as kill:
                with self.assertRaises(TimeoutError):
                    control.stop(output, timeout=0)
                run.assert_not_called()
                kill.assert_not_called()

    def test_live_skips_old_game(self):
        from unittest.mock import patch
        from threading import Event
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input'
            target = Path(directory) / 'output.json'
            source.write_bytes(json.dumps(duel(1)).encode() + b'\n')
            stop = Event()
            def append(_):
                state = json.loads(target.read_bytes())
                if source.stat().st_size == size:
                    self.assertEqual(state['status'], 'waiting')
                    with source.open('ab') as stream:
                        stream.write(json.dumps(duel(2)).encode() + b'\n')
                else:
                    self.assertEqual(state['viewer'], 2)
                    stop.set()
            size = source.stat().st_size
            with patch('arena.gcg_service.time.sleep', append):
                serve(source, target, stop=stop)
