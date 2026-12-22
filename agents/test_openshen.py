from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest

from agents.openshen import OpenShen, can_attack
from arena.match import DECKS, match
from bridge import ELEMENTS


class DefaultTreeTest(unittest.TestCase):
    def test_opening(self):
        cards = [Obj(id=i, definition_id=d) for i,d in enumerate([1,2,1,1,3])]
        self.assertEqual(OpenShen.redraw(cards), [2,3])
        player = Obj(character=[Obj(id=i, definition_id=d, defeated=i==2, health=10)
                                for i,d in enumerate([1407,1301,1507])], dice=[3,3,5,8,1])
        self.assertEqual(OpenShen.active(player,[0,1]), 1)
        self.assertEqual(OpenShen.reroll(player), [5,1])

    def test_priorities(self):
        bot = OpenShen()
        moves = [dict(verb=v, features=dict(elemental_cost=n, energy_cost=e))
                 for v,n,e in [('end_round',0,0),('tune',0,0),('play_card',0,0),
                               ('use_skill',1,0),('use_skill',3,0),('use_skill',3,2)]]
        row = dict(entities=[],legal_actions=moves)
        row['global'] = {'round':1}
        for i in [5,4,3,2,1]:
            self.assertEqual(bot.choose(row)[0], i)
            if i>1:
                moves.pop()
        self.assertEqual(bot.choose(row)[0], 0)
        row['global']['round'] = 2
        self.assertEqual(bot.choose(row)[0], 1)

    def test_switch_budget(self):
        team = {'dice_'+e:0 for e in ELEMENTS}
        team.update(dice_omni=1,dice_geo=3)
        c = dict(card_id=1407,features=dict(energy=0))
        self.assertTrue(can_attack(c,team,{'payment_geo':1}))
        self.assertFalse(can_attack(c,team,{'payment_omni':1}))

    def test_repeat(self):
        with TemporaryDirectory() as tmp:
            results = [match(['openshen','rule'], [DECKS['iansan']]*2,42,Path(tmp)/str(i),
                             headless=True,no_shuffle=True) for i in range(2)]
            self.assertEqual(results[0],results[1])
            self.assertGreater(results[0][0]['methods'][0]['openshen/use_skill'],0)
