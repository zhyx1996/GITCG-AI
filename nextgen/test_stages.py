from copy import deepcopy
import unittest

import torch
from .bench_value import public_rows
from .catalog import Catalog
from .features import batch
from .policy import Policy
from .stages import action_family


def log_fixture():
    players = []
    for seat in range(2):
        actor = dict(id=-1-seat,definition={"id":1203},variables=dict(
            health=9,maxHealth=10,alive=1,energy=0,maxEnergy=3,aura=0))
        players.append(dict(activeCharacterId=actor["id"],characters=[actor],declaredEnd=False,
                            hands=[999],dice=[4],pile=[88,99]))
    state = dict(phase="action",currentTurn=0,roundNumber=1,winner=None,players=players)
    return dict(store=[state],log=[dict(s={"$":0},r=True),dict(s=dict(phase="gameEnd",winner=0))])


class ValueTest(unittest.TestCase):
    def test_action_family(self):
        row = {"chosen": 0, "legal_actions": [{"verb": "switch"}]}
        self.assertEqual(action_family(row), "switch")
        self.assertEqual(action_family({"chosen": 2, "legal_actions": row["legal_actions"]}), "invalid")

    def test_no_privates_or_future(self):
        game = log_fixture()
        changed = deepcopy(game)
        for player in changed["store"][0]["players"]:
            player.update(hands=[123],dice=[8],pile=[99,88])
        rows = public_rows(game)
        self.assertEqual(rows,public_rows(changed))
        changed["log"][-1]["s"]["winner"] = 1
        other = public_rows(changed)
        self.assertNotEqual(rows[0]["outcome"],other[0]["outcome"])
        catalog = Catalog()
        features = batch(rows,catalog,state_only=True)
        for key,value in batch(other,catalog,state_only=True).items():
            self.assertTrue(torch.equal(features[key],value))
        model = Policy()
        logits,values,_ = model(**features)
        self.assertIsNone(logits)
        values.sum().backward()
        self.assertIsNone(model.policy[-1].weight.grad)
        self.assertIsNotNone(model.value[-1].weight.grad)
        with self.assertRaises(ValueError):
            batch(rows,catalog)

    def test_unfinished(self):
        game = log_fixture()
        game["log"].pop()
        self.assertFalse(public_rows(game))
