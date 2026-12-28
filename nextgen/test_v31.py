import math
import tempfile
import unittest
from collections import Counter
from itertools import combinations as subsets
from pathlib import Path
from unittest.mock import patch

import torch
from bridge import check_payment, ELEMENTS
from .payments import combinations, payment_options, recovery, LIBEN, VANARANA, HALL


class PaymentsTest(unittest.TestCase):
    def test_multisets_match_validator(self):
        dice = [1,1,2,3,4,8,8]
        stock = tuple(dice.count(i) for i in range(1,9))
        for fixed, n, aligned, any_cost in ((0,0,0,0),(0,0,0,2),(0,0,3,1),(2,3,0,1),(3,1,2,0)):
            cost = Counter({0:any_cost,8:aligned})
            if fixed:
                cost[fixed] = n
            expected = set()
            for p in subsets(dice,n+aligned+any_cost):
                try:
                    check_payment(cost,p,dice)
                except ValueError:
                    continue
                expected.add(tuple(p.count(i) for i in range(1,9)))
            self.assertCountEqual(combinations(stock,fixed,n,aligned,any_cost),expected)

    def test_libens_and_omni(self):
        self.assertEqual(recovery([3,0,0,0,0,0,0,0],[(LIBEN,0)])[8:], [1,0,0])
        self.assertEqual(recovery([0]*7+[2],[(LIBEN,1)])[8:], [2,1,0])
        self.assertEqual(recovery([0,0,3,0,0,0,0,0],[(LIBEN,2),(HALL,0)])[8:], [1,1,2])

    def test_replaced_support_and_changed_order(self):
        from .settlement import progress_for
        slots = [[(3,LIBEN),(4,VANARANA),(5,LIBEN)],[],[]]
        # A new instance of the same card, and a transformed instance, both lose identity.
        final = {(6,LIBEN):.25,(4,VANARANA):.125,(5,HALL):.375}
        self.assertEqual(progress_for(slots,final)[:8],[0,-1,1,.125,0,-1,-1,-1])

    def test_tuning(self):
        stock = [1,1,1,0,0,0,0,1]
        own = {"ref":"self","kind":"team","features":dict(zip(
            ("dice_"+k for k in ELEMENTS),stock))}
        f = dict(elemental_cost=0,any_cost=1,same_cost=0,
                 **{"payment_"+k:int(k=="hydro") for k in ELEMENTS})
        move = dict(verb="tune",element="cryo",features=f)
        row = dict(entities=[own],legal_actions=[move])
        self.assertEqual([x[1] for x in payment_options(row)],[[2],[3]])
        move["allow_tuning_any_dice"] = True
        self.assertEqual(len(payment_options(row)),4)

    def test_support_order(self):
        stock = [1,0,2,0,0,0,0,1]
        a = recovery(stock,[(LIBEN,0),(VANARANA,0)])
        b = recovery(stock,[(VANARANA,0),(LIBEN,0)])
        self.assertEqual((a[2],a[8:]),(1,[3,1,0]))
        self.assertEqual((b[2],b[8:]),(2,[2,0,0]))

    def test_payment_multiplicity_and_recovery(self):
        stock = [2,1,1,0,0,0,0,0]
        own = {"ref":"self","kind":"team","features":dict(zip(
            ("dice_"+k for k in ELEMENTS),stock))}
        support = dict(ref="self/support/0",kind="support",side="self",card_id=LIBEN)
        f = dict(elemental_cost=0,any_cost=1,same_cost=0,
                 **{"payment_"+k:int(k=="hydro") for k in ELEMENTS})
        row = dict(entities=[own,support],legal_actions=[dict(verb="switch",features=f)])
        opts = payment_options(row)
        self.assertEqual(len(opts),3)
        self.assertAlmostEqual(sum(math.exp(o[3]) for o in opts),1)
        self.assertEqual({o[1][0]:o[2][25] for o in opts},{1:1,2:0,3:0})

    def test_no_handoff_uses_boundary_only(self):
        from .horizons import targets, WIDTH
        row = dict(phase="action",provenance=dict(game=1,step=0,seat=0),
                   pay31=[], settlement31={"end_board":[.2]*WIDTH,"settlement":[.4]*WIDTH},
                   **{"global":{"round":1}})
        label = targets([row],complete=True)[0]
        self.assertEqual(label["chain"],[.2]*WIDTH)
        self.assertEqual(label["settlement"],[.4]*WIDTH)
        self.assertNotIn("reply",label)
        self.assertNotIn("return",label)
        self.assertNotIn("round",label)

    def test_joint_logits_keep_base_mass_and_batch_identity(self):
        from .v31 import V31Policy, add_payments, PAY_WIDTH
        from .v3 import V3Policy
        from .rollout_pool import collate
        model = V31Policy().eval()
        options = [(0,[1],[1]*PAY_WIDTH,math.log(.9)),
                   (0,[2],[2]*PAY_WIDTH,math.log(.1)),(1,[],[0]*PAY_WIDTH,0.)]
        x = {"act_keep":torch.ones(1,2,dtype=torch.bool)}
        add_payments([{"pay31":options}],x)
        rows = [{k:v[0].numpy() for k,v in x.items()}, {"act_keep":x["act_keep"][0].numpy()}]
        features = dict(collate(rows))
        base = torch.tensor([[.2,.5],[.2,.5]])
        tokens = torch.randn(2,2,384)
        with patch.object(V3Policy,"forward",return_value=(((base,None,None),tokens,None),tokens)):
            scores = model(**features)[0]
        self.assertTrue(torch.isneginf(scores[1,2]))
        torch.testing.assert_close(scores[1,:2],base[1])
        torch.testing.assert_close(scores[0,:2].logsumexp(0),base[0,0])
        self.assertEqual(scores[0,2],base[0,1])
        scores[0,0].backward()
        self.assertGreater(model.payment["score"].weight.grad.norm().item(),0)

    def test_simulator_support_order(self):
        from agents.adapters import DECKS
        from arena.match import match, Player
        from baseline.baseline import RULES
        if RULES != "v7.3.0":
            self.skipTest("requires 7.3 simulator")
        original = Player.on_notify
        def observe(player, note):
            original(player,note)
            if player.seat == 0 and note.state.round_number == 1 and note.state.phase == 4:
                p = note.state.player[0]
                trace.append((list(p.dice),[(s.definition_id,s.variable_value) for s in p.support]))
        def pick(row,*args):
            moves = row["legal_actions"]
            for card in order:
                for i,a in enumerate(moves):
                    if a.get("action_id") == f"card/{card}":
                        return i
            return next(i for i,a in enumerate(moves) if a["verb"]=="end_round")
        for order in ([LIBEN,VANARANA],[VANARANA,LIBEN]):
            trace = []
            deck = dict(DECKS["bench"])
            deck["cards"] = order*2 + [i for i in deck["cards"] if i not in order][:26]
            with patch.object(Player,"on_notify",observe), tempfile.TemporaryDirectory() as d:
                match(["agent","rule"],[deck,DECKS["bench"]],733,Path(d)/"m",
                      headless=True,controller=pick,no_shuffle=True)
            dice, supports = trace[0]
            self.assertEqual([s for s,_ in supports][:2],order)
            expected = recovery([dice.count(i) for i in range(1,9)], supports)
            remaining, end = trace[-1]
            self.assertEqual(sum(expected[:8])+expected[8],len(dice)-len(remaining))
            self.assertEqual(expected[8],sum(v for s,v in end if s==LIBEN))
            self.assertEqual(sum(expected[:8]),sum(v for s,v in end if s==VANARANA))
