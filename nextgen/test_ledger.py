import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from arena.match import match, DECKS
from .catalog import Catalog
from .ledger import CardLedger, card_records, ledger_batch, legacy_snapshot, skill_effects
from .ledger_policy import LedgerPolicy
from .policy import Config
from .preview import supervised


class LedgerTest(unittest.TestCase):
    def test_private_and_unknown(self):
        snapshot = legacy_snapshot({})
        self.assertEqual(snapshot["legend"], [None, None])
        self.assertFalse(any(snapshot["known"]))
        self.assertEqual(list(card_records(snapshot)), [])
        for forbidden in ([1,330001,1,0,0,0], [1,330001,0,1,1,0], [1,330001,0,0,0,0]):
            with self.assertRaises(ValueError):
                list(card_records(dict(cards=[forbidden])))
        self.assertEqual(skill_effects()["skill/11013"], [1,2,0,0,1,2])

    def test_ledger(self):
        ledger = CardLedger([330001,331101,331101])
        ledger.played[1][330002] = 1
        row = dict(entities=[dict(ref="hand",card_id=331101)],
                   legal_actions=[dict(verb="tune",source="hand")])
        before = ledger.snapshot({})
        ledger.after_choice(row,0)
        after = ledger.snapshot({})
        self.assertEqual(before["cards"][1][4],0)
        self.assertEqual(after["cards"][1][4],1)
        self.assertEqual(len(list(card_records(after))),3)

    def test_match_and_gradient(self):
        with TemporaryDirectory() as folder:
            _, rows = match(["rule","rule"],[DECKS["raiden"],DECKS["iansan"]],53,
                            Path(folder)/"game",headless=True,no_shuffle=True,preview_labels=True)
        for row in rows:
            snapshot = row["card_ledger"]
            self.assertEqual(sum(card[2] for card in snapshot["cards"]),30)
            self.assertEqual(snapshot["legend"],list(row["provenance"]["legend_used"].values()))
            self.assertTrue(all(not side or (played and not (initial or tuned or discarded))
                                for side,_,initial,played,tuned,discarded in snapshot["cards"]))
        self.assertTrue(any(card[0] and card[3] for row in rows for card in row["card_ledger"]["cards"]))
        catalog = Catalog()
        rows = rows[:6]
        inputs = ledger_batch(rows,catalog)
        altered = [dict(row,history=[],public_history=None,
                        card_ledger=dict(row["card_ledger"],cards=row["card_ledger"]["cards"][::-1]))
                   for row in rows]
        torch.testing.assert_close(inputs,ledger_batch(altered,catalog))
        model = LedgerPolicy(Config(width=32,heads=4,layers=2))
        outputs,auxiliary,total = supervised(model,model.feedback.head,inputs,rows)
        self.assertGreater(total,0)
        (outputs[0][inputs["act_keep"]].mean()+auxiliary+outputs[1].mean()).backward()
        for weight in (model.encoder[0].block.query.weight,model.ledger_counts.weight,
                       model.feedback.score.weight,model.feedback.head.output[-1].weight):
            self.assertGreater(weight.grad.norm().item(),0)
