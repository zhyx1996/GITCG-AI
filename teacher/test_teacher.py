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
    def test_flash_meter(self):
        from pathlib import Path
        from .flash import Meter, spent
        from .client import request_body
        body = request_body("mock", [], 256, True)
        self.assertEqual(body["thinking"]["type"], "disabled")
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
