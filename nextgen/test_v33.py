import unittest
from unittest.mock import patch

import torch
from .v32 import V32Policy
from .v33 import V33Policy, hand_batch, hand_features


class HandTest(unittest.TestCase):
    def test_character_skills_before_active_selection(self):
        from .catalog import Catalog
        from .v33 import character_skills
        from .v2_ppo_train import expand
        catalog = Catalog(rules="v7.3.0")
        table = character_skills(catalog.rules)
        self.assertEqual(len(table), 157)
        keys = {k for group in table.values() for k, _ in group}
        self.assertEqual(len(keys), 465)
        self.assertEqual(keys - catalog.index.keys(), {13171,13172,13173,13174})
        from .v33_catalog import extend
        extend(catalog)
        self.assertFalse(keys - catalog.index.keys())
        self.assertFalse(set(table) - catalog.index.keys())
        entities = [dict(side=side, kind="character", ref=f"{side}/character/{i}",
                         card_id=key, features=dict(active=0,slot=i))
                    for side in ("self","opponent") for i,key in enumerate((1303,1317,6606))]
        row = dict(entities=entities,phase="mulligan",legal_actions=[])
        with patch("nextgen.v33.ledger_batch",side_effect=lambda *a, **kw: dict(enc_keep=torch.ones(1,7))):
            x = hand_batch([row],catalog,state_only=True)
            y = expand(hand_batch([row],catalog,state_only=True,indexed=True),catalog,"cpu")
        self.assertEqual(x["skill_owner"].tolist(),[[i for i in range(1,7) for _ in range(3)]])
        self.assertEqual(x["skill_info"][0,2,[15,21]].tolist(), [4,2])
        self.assertFalse(torch.equal(x["skill_card"][0,5],x["skill_card"][0,8]))
        self.assertTrue(torch.equal(x["skill_card"],y["skill_card"]))
        self.assertTrue(torch.equal(x["skill_owner"],y["skill_owner"]))
        self.assertEqual(row["legal_actions"],[])

    def test_target_prices_when_unpayable(self):
        from gitcg.proto.rpc_pb2 import ActionRequest
        from .features import planning_info, card_details
        from .mcp_archive import visible_observation
        from .catalog import Catalog
        own = dict(hand_card=[dict(id=11, definition_id=312012, attachment=[
            dict(definition_id=201,description_dictionary={"[T]":"3","private":"123"})])], character=[])
        entities = [dict(side="self",ref="self/hand_card/0",kind="hand_card",features=dict(slot=0),
                         card_id=312012)] + [dict(side="self",ref=f"self/character/{i}",
                         kind="character",features=dict(slot=i)) for i in range(2)]
        req = ActionRequest()
        for target, price in [(81,1),(82,2),(9999,2)]:
            a = req.action.add(validity=3)
            a.play_card.card_id = 11
            a.play_card.target_ids.append(target)
            a.required_cost.add(type=8,count=price)
        links = []
        plans = planning_info(req, own, visible={81:entities[1],82:entities[2]},targets=links)
        details = card_details(dict(player=[own,{}]),0)
        self.assertEqual(details["self/hand_card/0"]["attachment_counters"],[{"[T]":3}])
        self.assertEqual(len(links),2)
        row = dict(entities=entities,planning=plans,planning_targets=links,
                   legal_actions=[],card_details=details)
        visible_observation(row)
        with self.assertRaises(ValueError):
            visible_observation(dict(row,planning_targets=[[0,["opponent/hand_card/0"]]]))
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,4))):
            x = hand_batch([row],Catalog(),state_only=True)
        self.assertEqual(x["skill_owner"].tolist(),[[2,3]])
        self.assertEqual(x["skill_info"][0,:,8].tolist(),[1,2])
        self.assertTrue(x["entity_counters"][0,1].any())
        self.assertFalse(row["legal_actions"])

    def test_visible_tag_namespaces(self):
        from .features import card_details
        from .mcp_archive import visible_observation
        me = dict(character=[dict(tags=31,entity=[dict(type=6,equipment=2)])],
                  hand_card=[dict(tags=3)])
        details = card_details(dict(player=[me,dict(hand_card=[dict(tags=3)])]),0)
        self.assertEqual(len(details),3)
        entities = [dict(ref=r,kind=k,side="self",features={"slot":0})
                    for r,k in zip(details,["character","equipment","hand_card"])]
        row = dict(entities=entities,card_details=details,legal_actions=[])
        visible_observation(row)
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,4))):
            x = hand_batch([row],None,state_only=True)["entity_flags"][0]
        self.assertEqual(x[1,:5].sum(),5)
        self.assertEqual(x[2,9],1)
        self.assertEqual(x[3,5:7].sum(),2)

    def test_live_costs_without_legal_moves(self):
        from arena.gcg_candidates import visible_quotes
        from arena.gcg_model_input import context_to_row
        from arena.test_protocol_input import duel
        from arena.protocol_input import context
        from .catalog import Catalog
        data = duel(1)
        row = context_to_row(context(data))
        self.assertEqual(row["decision_context"],dict(engine_phase=3,turn_is_self=True,self_ended=False))
        field = data["duel"]["field_list"][0]
        price = dict(card_guid=11,card_id=1101,cost_list=[dict(key=15,value=4)])
        q = dict(play_card_cost_list=[price],skill_costs=[dict(skill_id=14073,
                 cost_list=[dict(key=1,value=3),dict(key=17,value=1)])])
        quotes = visible_quotes(row,field,q)
        row["_capture_meta"]["visible_quotes"] = quotes
        x = hand_batch([row],Catalog(),state_only=True)
        self.assertTrue(x["entity_counters"][0,2].any())
        self.assertEqual(x["card_extra"][0,2,[6,12,13]].tolist(),[4,1,0])
        info = x["skill_info"][0]
        live = info[(info[:,24] == 0) & (info[:,25] == 1)]
        self.assertEqual(live[:,[9,5]].tolist(), [[3,1]])
        self.assertEqual(row["legal_actions"],[])
        q["play_card_cost_list"].append(dict(price,cost_list=[]))
        self.assertEqual(len(visible_quotes(row,field,q)),1)

    def test_snapshot_without_request(self):
        from .features import state_costs
        from .mcp_archive import visible_observation
        from .catalog import Catalog
        own = dict(hand_card=[dict(definition_cost=[dict(type=8,count=3)])],
                   initiative_skill=[dict(definition_id=14073,definition_cost=[dict(type=9,count=2)])])
        row = dict(entities=[dict(side="self",kind="hand_card",ref="self/hand_card/0",
                                  features=dict(slot=0))],state_costs=state_costs(own),legal_actions=[])
        visible_observation(row)
        with self.assertRaises(ValueError):
            visible_observation(dict(row,state_costs=[["opponent/hand_card/0",None]]))
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,2))):
            x = hand_batch([row],Catalog(),state_only=True)
        self.assertEqual(x["hand_state"][0,1,[15,19]].tolist(),[3,1])
        self.assertEqual(x["skill_info"][0,0,[21,24,25]].tolist(),[2,1,1])
        self.assertTrue(x["skill_card"].any())
        self.assertFalse(x["card_extra"].any())

    def test_unavailable_plans_are_state_only(self):
        from gitcg.proto.rpc_pb2 import ActionRequest
        from .features import planning_info
        from .mcp_archive import visible_observation
        from .catalog import Catalog
        from .v2_ppo_train import expand
        req = ActionRequest()
        own = dict(hand_card=[dict(id=11,definition_id=312012),dict(id=12,definition_id=312012)],
                   character=[dict(id=21,definition_id=1701)])
        for target in (111,222):
            a = req.action.add(validity=4)
            a.use_skill.skill_definition_id = 14073
            a.use_skill.target_ids.append(target)
            a.required_cost.add(type=9,count=2)
        a = req.action.add(validity=3,is_fast=True)
        a.switch_active.character_id = 21
        a.required_cost.add(type=0,count=1)
        req.action.add(validity=3).elemental_tuning.removed_card_id = 11
        req.action.add(validity=2).play_card.card_id = 11
        a = req.action.add()
        a.play_card.card_id = 12
        a.play_card.will_be_effectless = True
        plans = planning_info(req,own)
        self.assertEqual(len(plans),5)
        self.assertNotIn("222",str(plans))
        entities = [dict(side="self",kind=k,ref=f"self/{k}/{i}",features=dict(slot=i))
                    for k,i in [("hand_card",0),("hand_card",1),("character",0)]]
        row = dict(entities=entities,planning=plans,legal_actions=[dict(verb="end_round")])
        visible_observation(row)
        with self.assertRaises(ValueError):
            visible_observation(dict(row,planning=[["play_card","opponent/hand_card/0",0,False,[0]*12]]))
        catalog = Catalog()
        with patch("nextgen.v33.ledger_batch",side_effect=lambda *a,**kw:dict(enc_keep=torch.ones(1,4))):
            x = hand_batch([row],catalog)
            y = expand(hand_batch([row],catalog,indexed=True),catalog,"cpu")
        self.assertTrue(torch.equal(x["skill_card"],y["skill_card"]))
        self.assertTrue(x["skill_card"].any())
        self.assertEqual(x["skill_info"][0,0,[9,16]].tolist(),[2,1])
        extra = x["card_extra"][0]
        self.assertEqual(extra[1,[16,26,22]].tolist(),[1,1,0])
        self.assertEqual(extra[2,[14,22]].tolist(),[1,1])
        self.assertEqual(extra[3,[0,17,22]].tolist(),[1,1,1])
        self.assertEqual(row["legal_actions"],[dict(verb="end_round")])

    def test_hand_quote_identity_and_unknown(self):
        from gitcg.proto.rpc_pb2 import ActionRequest, ACTION_VALIDITY_NO_DICE, ACTION_VALIDITY_NO_TARGET
        from .features import hand_quotes
        from .mcp_archive import visible_observation
        req = ActionRequest()
        own = dict(hand_card=[dict(id=i, definition_id=312012) for i in range(1,5)])
        for key, validity, price in [(2,ACTION_VALIDITY_NO_DICE,2),(1,0,0),(3,0,1),
                                     (3,0,2),(4,ACTION_VALIDITY_NO_TARGET,0)]:
            act = req.action.add(validity=validity)
            act.play_card.card_id, act.play_card.card_definition_id = key, 312012
            if price:
                act.required_cost.add(type=8,count=price)
        refs = [f"self/hand_card/{i}" for i in range(4)]
        details = {}
        hand_quotes(req, own, details)
        self.assertEqual(set(details),set(refs[:2]))
        row = dict(entities=[dict(ref=r,side="self",kind="hand_card",features=dict(slot=i))
                             for i,r in enumerate(refs)],card_details=details)
        visible_observation(row)
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,5))):
            x = hand_batch([row],None)["card_extra"][0]
        self.assertEqual(x[1,12:14].tolist(),[1,1])
        self.assertEqual(x[2,[8,12,13]].tolist(),[2,1,-1])
        self.assertFalse(x[3:].any())
        details[refs[0]]["quote"]["cost"].append(9)
        with self.assertRaises(ValueError):
            visible_observation(row)

    def test_discount_when_short_of_dice(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from arena.match import match, DECKS, Player, RULES
        from gitcg import SwitchHandsResponse
        from teacher.collect import rule
        if RULES != "v7.3.0":
            self.skipTest("requires 7.3 simulator")
        deck = dict(DECKS["bench"])
        deck["cards"] = [322015,312012,322020,322004,322016] + deck["cards"][5:]
        seen = {}
        def choose(row, *args):
            moves = row["legal_actions"]
            if row["global"]["round"] == 1:
                card = next(e for e in row["entities"] if e.get("card_id")==312012 and e["kind"]=="hand_card")
                quote = row["card_details"][card["ref"]]["quote"]
                playable = any(m.get("source")==card["ref"] and m["verb"]=="play_card" for m in moves)
                seen[row["entities"][0]["features"]["dice_count"]] = quote["cost"][0], quote["playable"], playable
                for verb in ("card/322020","switch","end_round"):
                    for i,m in enumerate(moves):
                        if m.get("action_id")==verb or m["verb"]==verb:
                            return i
            return rule(moves)
        with TemporaryDirectory() as tmp, patch.object(Player,"on_switch_hands",lambda *_: SwitchHandsResponse()):
            match(["agent","rule"],[deck,DECKS["bench"]],23456,Path(tmp)/"g",
                  headless=True,controller=choose,no_shuffle=True)
        self.assertEqual(seen[8],(3,True,True))
        self.assertEqual(seen[2],(2,True,True))
        self.assertEqual(seen[1],(2,False,False))
        self.assertEqual(seen[0],(2,False,False))

    def test_dynamic_counter(self):
        from .features import card_details
        card = dict(description_dictionary={"[GCG_TOKEN_COUNTER]":"2","private":"9"})
        obs = dict(player=[dict(hand_card=[card]),dict(hand_card=[card])])
        ref = "self/hand_card/0"
        details = card_details(obs,0)
        self.assertEqual(set(details),{ref})
        self.assertEqual(details[ref]["counters"],{"[GCG_TOKEN_COUNTER]":2})
        entity = dict(kind="hand_card",side="self",ref=ref,features=dict(slot=0))
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,2))):
            x = hand_batch([dict(entities=[entity],card_details=details)],None)
        self.assertTrue(x["entity_counters"][0,1].any())

    def test_forced_switch_sees_opponent_end(self):
        from types import SimpleNamespace
        from arena.preparation import decide
        from legacy.model import EF, numeric
        from unittest.mock import Mock
        bot = Mock(top_p=1.,last_logp=0.)
        bot.decide.return_value = dict(action=0)
        for seat in (0,1):
            for ended in (False,True):
                player = Mock(seat=seat,pending=[],run=SimpleNamespace(preparation=[]))
                sides = [dict(character=[dict(id=42)],declared_end=not ended),dict(declared_end=ended)][::1-2*seat]
                obs = dict(player=sides, phase=3)
                if seat == 0:  # protobuf omits current_turn when it is zero
                    obs["current_turn"] = 1
                with patch("arena.preparation.player_view",return_value=obs), patch(
                        "arena.preparation.entities_for",return_value=([],{})), patch(
                        "arena.preparation.visible_resources",return_value=[]):
                    decide(player,bot,"forced_switch",[42])
                row = bot.decide.call_args.args[0]["row"]
                self.assertEqual(row["decision_context"],dict(engine_phase=3,turn_is_self=False,self_ended=not ended))
                features = row["global"]
                self.assertEqual(numeric(dict(features=features),EF)[EF.index("opp_ended_round")],int(ended))

    def test_decision_context_distinguishes_turn_end_and_phase(self):
        from .mcp_archive import visible_observation
        base = dict(engine_phase=3, turn_is_self=False, self_ended=False)
        rows = [dict(entities=[])] + [dict(entities=[],decision_context=dict(base,**change))
                for change in ({},dict(engine_phase=4),dict(turn_is_self=True),dict(self_ended=True))]
        for row in rows:
            visible_observation(row)
        with self.assertRaises(ValueError):
            visible_observation(dict(entities=[],decision_context=dict(base,private=1)))
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(len(rows),1))):
            x = hand_batch(rows,None)["card_extra"][:,0]
        self.assertFalse(x[0].any())
        self.assertEqual(len(torch.unique(x,dim=0)),len(rows))

    def test_katheryne_round_refresh(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from arena.match import match, DECKS, Player, RULES
        from gitcg import SwitchHandsResponse
        from teacher.collect import rule
        if RULES != "v7.3.0":
            self.skipTest("requires 7.3 simulator")
        deck = dict(DECKS["lib15"])
        deck["cards"] = sorted(deck["cards"], key=lambda k:k != 322002)
        observations = []

        def choose(row, *args):
            moves = row["legal_actions"]
            for i, move in enumerate(moves):
                if move.get("action_id") == "card/322002":
                    return i
            for e in row["entities"]:
                if e.get("card_id") == 322002 and e["kind"] == "support" and e["side"] == "self":
                    ready = bool(row["card_details"].get(e["ref"], {}).get("per_round"))
                    observations.append((row["global"]["round"], ready))
                    if ready:
                        for i, move in enumerate(moves):
                            if move["verb"] == "switch":
                                return i
            return rule(moves)

        with TemporaryDirectory() as tmp, patch.object(Player,"on_switch_hands",lambda *_: SwitchHandsResponse()):
            match(["agent","rule"],[deck,DECKS["bench"]],23456,Path(tmp)/"g",
                  headless=True,controller=choose,no_shuffle=True)
        turn = observations[0][0]
        self.assertEqual(observations[:2], [(turn,True),(turn,False)])
        self.assertIn((turn+1,True), observations)

    def test_counts_and_flags(self):
        self.assertEqual(hand_features(None), [0]*7)
        self.assertEqual(hand_features([]), [0]*6+[1])
        self.assertEqual(hand_features([201,202,202,204,206,207,208]), [1,2,1,1,1,1,1])
        self.assertEqual(hand_features([dict(id=204,count=3)]), [0,0,3,0,0,0,1])

    def test_same_card_different_slots(self):
        entities = [dict(kind="hand_card", side="self", card_id=332001, features=dict(slot=i))
                    for i in (1, 0)]
        rows = [dict(entities=entities,own_modifiers=[[dict(id=208)],[]]),
                dict(entities=entities,_capture_meta=dict(hand_mods={"0":[208],"1":[]})),
                dict(entities=entities)]
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(3,3))):
            h = hand_batch(rows,None)["hand_state"]
        self.assertTrue(torch.equal(h[0],h[1]))
        self.assertEqual(h[0,:,5].tolist(),[0,0,1])
        self.assertFalse(h[2].any())

    def test_direct_inputs(self):
        old = V33Policy()
        with torch.no_grad():
            old.detail_gain.fill_(0.0002)
        new = V33Policy()
        new.enable_direct_inputs()
        new.load_state_dict(old.state_dict())
        self.assertFalse(new.detail_gain.requires_grad)
        w = new.detail_projection
        x = torch.randn(3, old.resource.in_features)
        for shift, part in zip((1,2,0,0), w.chunk(4, dim=1)):
            expected = old.detail_gain * old.resource(x).roll(shift, -1)
            torch.testing.assert_close(torch.nn.functional.linear(x, part), expected)
        restored = V33Policy()
        restored.load_state_dict(new.state_dict())
        self.assertTrue(torch.equal(restored.detail_projection, w))

    def test_upgrade(self):
        old = V32Policy()
        new = V33Policy()
        new.inherit(old.state_dict())
        self.assertFalse(new.hand_projection.weight.any())
        self.assertEqual(set(new.state_dict())-set(old.state_dict()), {"hand_projection.weight", "detail_gain"})
        with self.assertRaises(ValueError):
            new.inherit(new.state_dict())
    def test_public_support_attachment_and_hidden_hand(self):
        from arena.test_protocol_input import duel
        from arena.protocol_input import context
        from arena.gcg_model_input import context_to_row
        raw = duel(1)
        data = raw["duel"]
        data["field_list"][0]["modify_zone_map"] = {"13": dict(card_list=[31])}
        data["field_list"][1]["modify_zone_map"] = {"21": dict(card_list=[32])}
        for guid, cid in [(31, 204), (32, 999999)]:
            data["card_list"].append(dict(guid=guid, id=cid, controller_id=guid-30,
                                          is_show=True, token_list=[dict(key=16,value=3)]))
        row = context_to_row(context(raw))
        self.assertEqual(row["card_details"], {"self/support/0": {
            "tags": 2, "mods": [dict(id=204, tokens={16: 3})]}})
        self.assertNotIn("999999", str(row))

    def test_nested_mods_and_round_flag(self):
        from .features import card_details
        obs = dict(player=[dict(character=[dict(entity=[dict(type=6,
                    has_usage_per_round=True, attachment=[dict(definition_id=208)])])]),
                           dict(hand_card=[dict(attachment=[dict(definition_id=201)])])])
        detail = card_details(obs, 0)
        ref = "self/character/0/equipment/0"
        self.assertEqual(list(detail), [ref])
        with patch("nextgen.v33.ledger_batch",return_value=dict(enc_keep=torch.ones(1,2))):
            x = hand_batch([dict(entities=[dict(ref=ref,side="self",kind="equipment")],
                                 card_details=detail)],None)
        self.assertEqual(x["hand_state"][0,1,5],1)
        self.assertTrue(x["entity_counters"][0,1].any())
