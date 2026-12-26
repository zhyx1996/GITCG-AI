import json
import unittest
from unittest.mock import patch
from arena.test_protocol_input import duel
import arena.gcg_benchmark as benchmark


class BenchmarkReportTest(unittest.TestCase):
    def test_native_payment_and_speed(self):
        from collections import Counter
        from arena.gcg_candidates import payment
        dice = ['anemo','omni','geo']
        f, _ = payment([dict(key=17,value=2)],dice,0)
        action = dict(features=dict(f,fast=0))
        check = dict(fast=False,dice=2,costs=[[5,2]])
        self.assertEqual(list(benchmark.check_features(action,check,Counter(dice))),[])
        action['features'].update(fast=1,payment_anemo=0,payment_geo=1)
        self.assertEqual(list(benchmark.check_features(action,check,Counter(dice))),['speed','payment'])

    def test_deck_fixture_and_truncated_end(self):
        f=json.loads(self.fake_fixture(expected=[['declareEnd',None,[],None]]))
        f.update(initial=[332005,332005],final_step=False)
        m,r=self.fake_rules(benchmark,dict(verb='end_round'))
        with m,r:
            report=benchmark.evaluate([json.dumps(f)])
        self.assertEqual(report['coverage']['incomplete_games'],[0])

    def test_action_key_and_payment_independence(self):
        row=dict(verb='use_skill',action_id='skill/22011',source='self/character/0',target='opponent/character/0',features=dict(dice_cost=3,payment_cryo=3),element='cryo')
        other=dict(row,features=dict(dice_cost=3,payment_omni=1,payment_cryo=2))
        self.assertEqual(benchmark.key(row),benchmark.key(other))
        for verb,want in [('switch','switchActive'),('tune','elementalTuning'),('play_card','playCard'),('use_skill','useSkill'),('end_round','declareEnd')]:
            self.assertEqual(benchmark.key(dict(verb=verb,action_id='skill/15101',source='self/hand_card/0',element='cryo'))[0],want)

    def fake_fixture(self, game=0, step=0, shard=0, expected=(), sources=()):
        raw=duel(1)
        return json.dumps(dict(game=game,step=step,shard=shard,deck=f'{game}:1/2/3',duel=raw['duel'],legend=[False,False],expected=list(expected),quote={}))

    def fake_rules(self, benchmark, action):
        row=dict(entities=[dict(side='opponent',kind='character',ref='opponent/character/2',card_id=1309,features=dict(active=1,slot=2)),dict(side='self',kind='character',ref='self/character/1',card_id=2305,features=dict(active=1,slot=1))],legal_actions=[action],_capture_meta=dict(rules='v7.3.0',warnings=[]))
        return patch.object(benchmark,'model_row',lambda board,state,worker:row),patch.object(benchmark,'Rules')

    def test_implicit_target_normalization_is_not_exact(self):
        action=dict(verb='use_skill',source='self/character/1',action_id='skill/23051')
        m,r=self.fake_rules(benchmark,action)
        with m,r:
            got=benchmark.evaluate([self.fake_fixture(expected=[['useSkill',23051,['opponent/character/2'],None]])],range(1),{0})
        self.assertEqual(got['totals']['exact'],0)
        self.assertEqual(got['totals']['normalized_exact'],1)
        self.assertEqual(got['totals']['implicit_target_skills'],1)
        self.assertEqual(got['totals']['miss'],0)
        self.assertEqual(got['totals']['extra'],0)

    def test_different_explicit_target_is_reported(self):
        action=dict(verb='use_skill',source='self/character/1',action_id='skill/23051',target='opponent/character/2')
        m,r=self.fake_rules(benchmark,action)
        with m,r:
            got=benchmark.evaluate([self.fake_fixture(expected=[['useSkill',23051,['opponent/character/2'],None]])],range(1),{0})
        self.assertEqual(got['totals']['normalized_exact'],1)
        self.assertEqual(got['totals']['miss'],0)
        self.assertEqual(got['issues'],[])
        with m,r:
            wrong=benchmark.evaluate([self.fake_fixture(expected=[['useSkill',23051,['opponent/character/1'],None]])],range(1),{0})
        self.assertEqual(wrong['totals']['normalized_exact'],0)
        self.assertEqual((wrong['totals']['miss'],wrong['totals']['extra']),(1,1))
        self.assertEqual({i['tag'] for i in wrong['issues']},{'miss','extra'})

    def test_duplicate_and_missing_games_do_not_silently_pass(self):
        line=self.fake_fixture(shard=0)
        action=dict(verb='end_round')
        m,r=self.fake_rules(benchmark,action)
        with m,r:
            missing=benchmark.evaluate([line],range(2),{0,54})
            self.assertEqual(missing['coverage']['missing_games'],[1])
            self.assertEqual(missing['coverage']['shards'],[0])
            self.assertEqual(missing['coverage']['missing_shards'],[54])
            with self.assertRaisesRegex(ValueError,'outside selected'):
                benchmark.evaluate([line],range(1),{54})
            with self.assertRaisesRegex(ValueError,'duplicate or out-of-order'):
                benchmark.evaluate([line,line],range(1),{0})

    def test_step_zero_is_required(self):
        line=json.loads(self.fake_fixture(step=1))
        m,r=self.fake_rules(benchmark,dict(verb='end_round'))
        with m,r,self.assertRaisesRegex(ValueError,'start at step 0'):
            benchmark.evaluate([json.dumps(line)],range(1),{0})

    def test_pair_coverage_and_shard_overlap(self):
        lines=[]
        for g,sh in [(0,0),(1,0),(2,54),(3,54)]:
            f=json.loads(self.fake_fixture(game=g,shard=sh,expected=[['declareEnd',None,[],None]]))
            # Each two-game pairing reports the same original deck from both seats.
            f['deck']=f'{g//2}:1/2/3'
            f['duel']['controller_id']=1+g%2
            lines.append(json.dumps(f))
        m,r=self.fake_rules(benchmark,dict(verb='end_round'))
        with m,r:
            got=benchmark.evaluate(lines,range(4),{0,54})
        self.assertEqual(got['totals']['normalized_exact'],4)
        self.assertEqual(got['coverage']['distinct_decks'],2)
        self.assertEqual(got['coverage']['distinct_decks_both_seats'],2)
        self.assertEqual(got['coverage']['shard_identity_overlap'],0)
        self.assertEqual(got['coverage']['shards'],[0,54])


if __name__ == '__main__': unittest.main()
