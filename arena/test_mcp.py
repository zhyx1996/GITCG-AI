import json
from pathlib import Path
import sys
import tempfile
import unittest
from importlib.util import find_spec

from .mcp_server import DEFAULT_CHECKPOINT


class ConfigurationTest(unittest.TestCase):
    def test_public_catalog(self):
        from .mcp_server import DECKS, public_catalog
        from teacher.rules import enrich
        cards, references = public_catalog()
        for deck in DECKS.values():
            for key in deck["characters"] + deck["cards"]:
                self.assertIn(str(key), cards)
        view = {"定义": {"1614": cards["1614"]}}
        enrich(view, cards, references)
        self.assertTrue(cards["1614"].startswith("莉奈娅 "))
        self.assertEqual(view["技能类别"]["16141"], "捕获方案/普通攻击")
        self.assertIn("116143", view["关联说明"])

    def test_default_transformer_prefers_completed_kaveh(self):
        latest = Path("runs/v2-kaveh-02/last.pt")
        if not latest.is_file():
            latest = Path("runs/v2-kaveh-01/last.pt")
        if not latest.is_file():
            latest = Path("runs/v2-online-05/last.pt")
        if Path("runs/v2-multi-01-last/manifest.json").exists():
            latest = Path("runs/v2-multi-01-last/last.pt")
        from nextgen.opponent import completed
        self.assertEqual(DEFAULT_CHECKPOINT, completed() or (latest if latest.exists() else Path("runs/v2-online-04/last.pt")))


@unittest.skipUnless(find_spec("mcp"), "optional MCP SDK")
class StdioTest(unittest.IsolatedAsyncioTestCase):
    async def test_default_transformer_starts(self):
        if not DEFAULT_CHECKPOINT.is_file():
            self.skipTest("default Transformer checkpoint is not present")
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        with tempfile.TemporaryDirectory() as tmp:
            params = StdioServerParameters(command=sys.executable,
                args=["-m", "arena.mcp_server", "--output", tmp])
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                await session.initialize()
                reply = await session.call_tool("start_game", dict(
                    deck="raiden", opponent="transformer", opponent_deck="raiden",
                    seat=0, seed=6392, concise=True))
                self.assertFalse(reply.isError, str(reply.content)[:200])
                game = reply.structuredContent
                self.assertEqual(game["status"], "choose")
                abandoned = await session.call_tool("abandon", dict(game_id=game["game_id"]))
                self.assertFalse(abandoned.isError, str(abandoned.content)[:200])

    async def test_agent(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        with tempfile.TemporaryDirectory() as tmp:
            params = StdioServerParameters(command=sys.executable,
                args=["-m", "arena.mcp_server", "--output", tmp])
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                await session.initialize()

                async def call(tool, **kwargs):
                    reply = await session.call_tool(tool, kwargs)
                    self.assertFalse(reply.isError, str(reply.content)[:200])
                    return reply.structuredContent

                self.assertIn("rules", await call("rules"))
                names = await call("decks")
                self.assertIn("raiden", names)
                from .mcp_server import DECKS
                for key, deck in DECKS.items():
                    if "names" in deck:
                        self.assertEqual(names[key], deck["names"])
                        self.assertEqual(len((await call("decks", name=key))["cards"]), 30)
                self.assertEqual(len((await call("decks", name="raiden"))["cards"]), 30)
                self.assertTrue((await call("decks", name="raiden"))["expert"])
                self.assertNotIn("lib15", names)
                self.assertNotIn("bench", names)
                self.assertIn("bili-30888506-linea-dragon", names)
                blocked = await session.call_tool("start_game", dict(deck="raiden", opponent="transformer", opponent_deck="lib15"))
                self.assertTrue(blocked.isError)
                unsupported = await session.call_tool("start_game", dict(deck="lib15", opponent="expert"))
                self.assertTrue(unsupported.isError)
                self.assertEqual((await call("state"))["status"], "idle")
                self.assertIn("1407", await call("definitions", ids=[1407]))
                self.assertIn("莉奈娅", (await call("definitions", ids=[1614]))["1614"])
                first = await call("start_game", deck="raiden", opponent="expert", concise=True)
                self.assertEqual(first["status"], "choose")
                self.assertNotIn("术语", first["view"])
                await call("abandon", game_id=first["game_id"])
                current = await call("start_game", deck="iansan", seat=1)
                stale = first["decision"]
                self.assertEqual(current["status"], "choose")
                for turn in range(200):
                    if current["status"] != "choose":
                        break
                    view = current["view"]
                    self.assertNotIn("骰子", view["队伍"]["opponent"])
                    entities = next(value for key, value in view.items() if key.startswith("实体["))
                    self.assertFalse(any(row[1:3] == ["opponent", "hand_card"] for row in entities))
                    moves = next(value for key, value in view.items() if key.startswith("候选["))
                    if turn < 2:
                        for token, action in [(stale, 0), (current["decision"], len(moves))]:
                            reply = await session.call_tool("play", dict(decision=token, action=action, reason="测试"))
                            self.assertTrue(reply.isError)
                        self.assertEqual(current, await call("state"))
                    stale = current["decision"]
                    action = next((move[0] for move in moves if move[1]=="use_skill"), 0)
                    current = await call("play", decision=stale, action=action, reason="测试动作",
                                         strategy="测试整局策略" if turn == 0 else "",
                                         round_plan="测试回合计划" if turn == 0 else "",
                                         action_sequence_plan="测试连续行动" if turn == 0 else "")
                self.assertEqual(current["status"], "finished")
                recording = await call("recording", game_id=current["game_id"])
                self.assertIn("初始牌序", recording["privacy"])
                self.assertTrue(Path(tmp, current["game_id"], "training.jsonl").is_file())
                rows = [json.loads(line)["observation"] for line in
                        Path(tmp, current["game_id"], "training.jsonl").read_bytes().splitlines()]
                self.assertTrue(rows)
                for r in rows:
                    self.assertEqual(len(r["preview_v1"]), len(r["legal_actions"]))
                self.assertIn("training.jsonl", recording["training"])
                log = Path(tmp)/current["game_id"]/"agent.jsonl"
                rows = [json.loads(line) for line in log.read_bytes().splitlines()]
                self.assertTrue(rows)
                self.assertEqual(rows[0]["provenance"]["strategy"], "测试整局策略")
                self.assertTrue(all(row["provenance"]["seat"] == 1 for row in rows))
                self.assertEqual(sum(row["provenance"]["method"]=="agent" for row in rows), turn)
