import unittest
from arena.gcg_candidates import payment

class Costs(unittest.TestCase):
    def test_capture_keeps_checkpoint_vectors(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from .gcg_candidates import capture_engine
        cat = SimpleNamespace(rules="v7.3.0", tuned_encoder="full", patch_sha="test")
        with patch("agents.inference.Inference", return_value=SimpleNamespace(catalog=cat)):
            self.assertIs(capture_engine("checkpoint.pt").catalog, cat)

    def test_capture_rejects_wrong_tuned_version(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from .gcg_candidates import capture_engine
        cat = SimpleNamespace(rules="v7.2.0", tuned_encoder="wrong")
        with patch("agents.inference.Inference", return_value=SimpleNamespace(catalog=cat)):
            with self.assertRaises(ValueError):
                capture_engine("checkpoint.pt")

    def test_energy(self):
        self.assertIsNone(payment([dict(key=1,value=2)],[],1))
    def test_matching(self):
        c=[dict(key=3,value=2)]
        self.assertIsNone(payment(c,['geo','hydro'],0))
        self.assertEqual(payment(c,['geo','omni'],0)[0]['payment_omni'],1)
    def test_no_double_spend(self):
        c=[dict(key=14,value=1),dict(key=16,value=1)]
        self.assertIsNone(payment(c,['omni','geo'],0))
    def test_unknown(self):
        self.assertIsNone(payment([dict(key=19,value=1)],['omni'],3))
    def test_special_energy(self):
        c=[dict(key=19,value=3),dict(key=14,value=1)]
        self.assertIsNone(payment(c,['electro'],3,{20:4}))
        self.assertEqual(payment(c,['electro'],0,{19:3})[0]['dice_cost'],1)

from pathlib import Path
from arena.gcg_candidates import Rules, resolve
from arena.gcg_action_audit import audit


@unittest.skipUnless(Path(__file__).with_name('piovium').joinpath('node_modules/@gi-tcg/core').exists(),
                     'install arena/piovium dependencies')
class NativeRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = Rules().__enter__()
        cls.addClassCleanup(cls.worker.__exit__)

    def fixture(self):
        entities = []
        for side in ('self','opponent'):
            team = dict(dice_count=4, dice_pyro=3, dice_geo=1) if side=='self' else dict(dice_count=3)
            entities.append(dict(ref=side,kind='team',side=side,features=team))
            for slot,cid in enumerate([1303,1407,1701]):
                entities.append(dict(ref=f'{side}/character/{slot}',kind='character',side=side,
                    card_id=cid,features=dict(slot=slot,active=int(slot==0),hp=10,alive=1,energy=0)))
        for slot,cid in enumerate([312011,330012,312011,217011]):
            entities.append(dict(ref=f'self/hand_card/{slot}',kind='hand_card',side='self',
                                 features=dict(slot=slot),card_id=cid))
        return {'entities':entities,'global':{'round':1},'resources':[]}

    def test_rule_targets_duplicate_cards_talent_and_element(self):
        row = self.fixture()
        result = self.worker.project(row)
        self.assertEqual(result['issues'],[])
        plays = [a for a in result['actions'] if a['type']=='playCard']
        for slot in (0,2):
            self.assertEqual({tuple(a['targets']) for a in plays if a['source']==f'self/hand_card/{slot}'},
                             {(f'self/character/{i}',) for i in range(3)})
        self.assertFalse(any(a['source']=='self/hand_card/3' for a in plays))
        self.assertEqual({a['element'] for a in result['actions'] if a['type']=='elementalTuning'}, {'pyro'})
        quote = dict(card_guid=13,card_id=312011,cost_list=[dict(key=10,value=1)])
        side = dict(hand_zone=dict(card_list=[11,12,13,14]),character_zone=dict(card_list=[1,2,3]))
        def play(quotes):
            state = dict(cost_revision=dict(play_card_cost_list=quotes))
            return [a for a in resolve(row,state,side,result['actions']) if a['verb']=='play_card']
        override = dict(cost_revision=dict(reboot_dice_side_list=[dict(key=13,value=8)]))
        tunes = [a for a in resolve(row,override,side,result['actions']) if a['verb']=='tune']
        self.assertEqual({a['source'] for a in tunes if a['element']=='omni'}, {'self/hand_card/2'})
        actions = play([quote])
        self.assertEqual(len(actions),3)
        self.assertEqual({a['source'] for a in actions},{'self/hand_card/2'})
        self.assertEqual(play([quote,quote]),[])
        self.assertEqual(play([dict(quote,card_id=312028)]),[])
        self.assertEqual(play([dict(quote,cost_list=[dict(key=10,value=5)])]),[])

    def test_unknown_character_fails_closed_and_next_call_recovers(self):
        row = self.fixture()
        row['entities'][1]['card_id'] = 99999999
        self.assertIn('error',self.worker.project(row))
        self.assertTrue(self.worker.project(self.fixture())['actions'])

    def test_real_replays_when_available(self):
        paths = [('runs/gcg-service/replay-r3.jsonl',12,7),
                 ('runs/gcg-capture-test2/player-snapshots.jsonl',8,6)]
        if not all(Path(p).exists() for p,_,_ in paths):
            self.skipTest('local replays absent')
        for p,total,payments in paths:
            with open(p, encoding='utf8') as fp:
                records = list(audit(fp))
            self.assertEqual(len(records),total)
            self.assertTrue(all(x['matches'] for x in records))
            self.assertEqual(sum(x['payment_match'] is True for x in records),payments)
            self.assertFalse(any(x['payment_match'] is False for x in records))
