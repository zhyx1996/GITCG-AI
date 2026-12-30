from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import tempfile
import threading
import unittest
from unittest.mock import patch

import requests
from gitcg import Notification
from gitcg.proto import mutation_pb2 as m
from google.protobuf.json_format import ParseDict

from baseline.baseline import player_view
from nextgen.features import fixture, observe
from .client import Budget, Chat, parse_choice
from .collect import arguments, collect
from .verify import verified_rows
from .view import compact, load_cards, messages, public_events


def reply(text, usage=151):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"total_tokens": usage}}


class TeacherTests(unittest.TestCase):
    def test_visible_modifiers_follow_hand_slot(self):
        row = dict(entities=[dict(side="self", kind="hand_card", ref=f"self/hand_card/{i}",
                                  card_id=332001, features=dict(slot=i, cost=2)) for i in (1, 0)],
                   resources=[], legal_actions=[], own_modifiers=[[dict(id=208)], [dict(id=202, count=1)]])
        row["global"] = dict(round=3, opp_ended_round=False)
        prompt = messages(row, [], {}, {}, version="teacher-7.2-r1")
        cards = json.loads(prompt[-1]["content"])["实体[编号,方,类型,定义,属性]"]
        self.assertEqual(cards[0][-1], {"slot": 1, "cost": 2, "减费": 1})
        self.assertEqual(cards[1][-1], {"slot": 0, "cost": 2, "效果无效": True})

    def test_remaining_trigger_and_hand_detail_without_legacy_copy(self):
        row = dict(entities=[dict(side="self", kind="support", ref="self/support/0",
                                  card_id=322002, features=dict(slot=0)),
                             dict(side="self", kind="hand_card", ref="self/hand_card/0",
                                  card_id=332001, features=dict(slot=0))],
                   resources=[], legal_actions=[], card_details={
                       "self/support/0": dict(per_round=True, mods=[]),
                       "self/hand_card/0": dict(mods=[dict(id=204, count=2), dict(id=206)])})
        row["global"] = dict(round=3, opp_ended_round=False)
        prompt = messages(row, [], {}, {}, version="teacher-7.2-r1")
        cards = json.loads(prompt[-1]["content"])["实体[编号,方,类型,定义,属性]"]
        self.assertTrue(cards[0][-1]["本回合尚有触发次数"])
        self.assertEqual(cards[1][-1]["电击层数"], 2)
        self.assertTrue(cards[1][-1]["赋能"])

    def test_effort(self):
        from .client import request_body
        self.assertEqual(arguments(["--prompt-version","teacher-7.2-r6"]).reasoning_effort, "adaptive")
        self.assertIsNone(arguments(["--prompt-version","teacher-7.2-r6","--no-thinking"]).reasoning_effort)
        for level in ("low", "high"):
            args = arguments(["--reasoning-effort", level])
            body = request_body("mock", [], 512, args.no_thinking, args.reasoning_effort)
            self.assertEqual(body["reasoning_effort"], level)
            self.assertNotIn("thinking", body)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments(["--no-thinking", "--reasoning-effort", "low"])

    def test_r6_plans(self):
        plans = dict(strategy="保护核心", round_plan="留后手")
        choice = dict(action=1, reason="保留资源")
        self.assertEqual(parse_choice(compact(choice), 2, {}, plans), 1)
        for invalid in [choice, dict(choice, **plans, extra=0), dict(choice, **plans, action_id=1),
                        {**choice, **plans, "action":2}, {**choice, **plans, "strategy":"a"*101}]:
            log = {}
            with self.assertRaises(ValueError):
                parse_choice(compact(invalid), 2, log, {})
            self.assertFalse(log)

    def test_r6_session(self):
        from .session import Session
        session = Session()
        prompt = [dict(role="system", content="rules"),
                  dict(role="user", content=compact({"候选[]":[[0,"switch",1,[2],None]]}))]
        meta = dict(game="one", seat=0, step=0, round=1, reason="保护核心",
                    strategy="反击", round_plan="保留资源", reasoning_content="private")
        first = session.prepare(prompt, meta)
        session.accept(first, meta, 0)
        meta.update(step=1)
        second = session.prepare(prompt, meta)
        self.assertEqual(second[:2], first)
        self.assertNotIn("private", compact(second))
        self.assertEqual(json.loads(second[-1]["content"])["上步已执行"]["verb"], "switch")
        session.accept(second, meta, 0)
        for change, expected in [
                (dict(step=3), dict(strategy="反击", round_plan="保留资源")),
                (dict(step=4, round=2), dict(strategy="反击")),
                (dict(game="two", step=0), {}),
                (dict(seat=1, step=1), {})]:
            meta.update(change)
            current = session.prepare(prompt, meta)
            self.assertEqual(len(current), 2)
            self.assertEqual(json.loads(current[-1]["content"])["已有计划"], expected)
            session.accept(current, meta, 0)

    def test_r6_both_seats(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            path, report = collect(arguments(["--out",tmp,"--prompt-version","teacher-7.2-r6",
                                              "--side","both","--strategy","all","--games","2",
                                              "--reasoning-effort","adaptive"]))
            rows = list(verified_rows(path))
            seen = set()
            for row in rows:
                meta = row["provenance"]
                key = meta["game"], meta["seat"], meta["round"]
                self.assertEqual(meta["requested_effort"], "low" if key in seen else "high")
                seen.add(key)
            self.assertEqual({row["provenance"]["seat"] for row in rows}, {0,1})
            self.assertTrue(any(row["provenance"]["sequence_step"] for row in rows))
            self.assertEqual(len(report["games"]), 2)

    def test_flash_meter(self):
        from pathlib import Path
        from .flash import Meter, spent
        from .client import request_body
        body = request_body("mock", [], 256, True)
        self.assertEqual(body["thinking"]["type"], "disabled")
        body = request_body("mock", [], 256, native_thinking=True, native_thinking_type="enabled")
        self.assertEqual(body["thinking"]["type"], "enabled")
        with self.assertRaises(ValueError):
            request_body("mock", [], 256, native_thinking=True, native_thinking_type="bad")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ledger.sqlite"
            def send(_):
                return {"usage":dict(prompt_tokens=100,completion_tokens=5,total_tokens=105)}
            Meter(send, path)(body)
            self.assertEqual(spent(path), 360)
            with patch("teacher.flash.LIMIT", 361), self.assertRaises(RuntimeError):
                Meter(self.fail, path)(body)
            with self.assertRaises(RuntimeError):
                Meter(lambda _: {}, path)(body)
            self.assertGreater(spent(path), 360)

    def test_strict_local_index(self):
        self.assertEqual(parse_choice('{"action":1}', 2), 1)
        for text in ('{"action":true}', '{"action":1.0}', '{"action":"1"}', '{"action":-1}',
                     '{"action":2}', '{"action":1,"x":0}', '{"action":1,"action":0}', 'prefix {"action":1}'):
            with self.assertRaises(ValueError):
                parse_choice(text, 2)

    def test_budget_fail_closed(self):
        b = Budget(3, 1000, 64)
        body = {"messages": []}
        self.assertEqual(b.ask(lambda _: reply('{"action":0}'), body, 2, {}), 0)
        self.assertEqual(b.charged, 151)
        def timeout(_):
            raise requests.Timeout("secret in error")
        log = {}
        self.assertIsNone(b.ask(timeout, body, 2, log))
        self.assertNotIn("secret", compact(log))
        self.assertIsNone(b.ask(self.fail, body, 2, {}))
        self.assertEqual(b.calls, 2)
        self.assertGreater(b.charged, 151)
        self.assertIsNone(Budget(3, 20).ask(self.fail, body, 2, {}))
        no_usage = Budget(2, 10000)
        self.assertEqual(no_usage.ask(lambda _: reply('{"action":0}', None), body, 2, {}), 0)
        self.assertEqual(no_usage.halted, "usage_missing")
        self.assertIsNone(no_usage.ask(self.fail, body, 2, {}))

    def test_mock_and_endpoint_guard(self):
        self.assertEqual(arguments([]).mode, "mock")
        for url in ("http://example.org/api", "https://name:pw@example.org/api",
                    "https://example.org/api?key=secret"):
            with self.assertRaises(ValueError):
                Chat(url, "proxy", 1)
        with patch.dict("os.environ", {"GITCG_TEACHER_KEY": "not-for-localhost"}):
            local = Chat("http://localhost/chat", "proxy", 2)
            self.assertNotIn("Authorization", local.session.headers)
            self.assertFalse(local.session.proxies)
            local.close()

    def test_public_events(self):
        n = Notification()
        n.state.round_number = 3
        n.mutation.add().reset_dice.who = 1
        n.mutation.add().select_card_done.selected_definition_id = 999999
        for reason in (m.REMOVE_ENTITY_REASON_ELEMENTAL_TUNING, m.REMOVE_ENTITY_REASON_DISCARDED,
                       m.REMOVE_ENTITY_REASON_EVENT_CARD_PLAYED):
            x = n.mutation.add().remove_entity
            x.who, x.where, x.reason = 1, m.ENTITY_AREA_HAND, reason
            x.entity.definition_id = 332001 if reason == m.REMOVE_ENTITY_REASON_EVENT_CARD_PLAYED else 999999
        self.assertEqual(list(public_events(n, 0)), [[3, "敌", "打出", 332001]])

    def test_prompt_independent_of_private_data_and_labels(self):
        cards = load_cards()
        for seat in (0, 1):
            s = next(r for r in fixture(1729)["trace"] if r["kind"] == "action" and r["seat"] == seat)
            state = s["observation"]
            for p in state["player"]:
                p.pop("pile_count")
            other = state["player"][1-seat]
            n, k = other.pop("hand_count"), other.pop("dice_count")
            prompts = []
            for number in (2, 6):
                other["dice"] = [number]*k
                other["hand_card"] = [dict(id=-300-j, definition_id=990000+number) for j in range(n)]
                other["initiative_skill"] = [dict(definition_id=990000+number)]
                for p in state["player"]:
                    p["pile_card"] = [dict(id=-900, definition_id=990000+number)]
                view = player_view(ParseDict(state, Notification().state), seat)
                row = observe(seat, view, s["candidates"], [])
                row.update(chosen=number, outcome=number, next_public_count=number, hidden=990000+number)
                prompts.append(messages(row, [], cards, {"self":False, "opponent":False}))
            self.assertEqual(*prompts)
            self.assertNotIn("990002", compact(prompts[0]))
            self.assertNotIn("骰子", json.loads(prompts[0][1]["content"])["队伍"]["opponent"])

    def test_real_rpc_local_http(self):
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers.get("Authorization"), body))
                answer = '{"action":100000}' if len(calls) == 1 else '{"action":0}'
                result = reply(answer)
                if len(calls) == 2:
                    result["choices"][0]["message"]["reasoning_content"] = "test-provider-field"
                payload = compact(result).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
                args = arguments(["--mode","api","--out",tmp,"--model","local-stub","--endpoint",endpoint,
                                  "--max-calls","3","--token-budget","100000","--strategy","all"])
                with patch("builtins.print"):
                    path, report = collect(args)
            finally:
                server.shutdown()
                thread.join()
            private = (path/"provider-private.jsonl").read_text("utf8").splitlines()
            self.assertEqual(len(private), 1)
            self.assertEqual(json.loads(private[0])["request"], 2)
            for f in path.glob("*"):
                if f.name != "provider-private.jsonl":
                    self.assertNotIn("test-provider-field", f.read_text("utf8"))
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(p == "/v1/chat/completions" and auth is None for p,auth,b in calls))
            self.assertEqual(report["games"][0]["status"], "FINISHED")
            self.assertEqual(report["sources"]["failed"], 1)
            self.assertGreater(report["sources"]["budget_skip"], 0)
            self.assertEqual(report["budget"]["reported"], 453)
            self.assertEqual(report["teacher_rows"], 2)
            self.assertEqual([r["provenance"]["request"] for r in verified_rows(path)], [2,3])
            target = next(path.glob("teacher-*.jsonl"))
            target.write_text(target.read_text(encoding="utf8").replace('"imitation_weight":1.0',
                              '"imitation_weight":0.0'), encoding="utf8")
            with self.assertRaises(ValueError):
                list(verified_rows(path))
