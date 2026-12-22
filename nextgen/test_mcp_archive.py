from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .mcp_archive import build, compact
from .offline import mcp_examples


def mcp_fixture():
    observation = dict(
        phase="action", **{"global": {"round": 1}},
        entities=[
            dict(kind="team", side="self", ref="self", features=dict(hand_count=2, dice_count=2)),
            dict(kind="team", side="opponent", ref="opponent",
                 features=dict(hand_count=2, dice_count=2))],
        legal_actions=[dict(verb="end_round", features=dict(dice_cost=0))],
        history=[], resources=[], chosen=0)
    row = dict(schema="piovium-mcp-training-v1", game_id="test-game", step=2,
               seat=1, round=1, observation=observation, action=0, reason="",
               strategy="整局计划", round_plan="回合计划",
               action_sequence_plan="本次行动计划")
    report = dict(agents=["expert", "agent"], decks=["raiden", "raiden"], seed=1,
                  rules="v7.2.0", winner=1, rounds=1, steps=3,
                  methods=[{"deck/skill": 1}, {"agent": 1}])
    return report, [row]


class McpArchiveTest(unittest.TestCase):
    def test_build_and_read(self):
        report, rows = mcp_fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            game = root/"test-game"
            game.mkdir()
            (game/"report.json").write_text(compact(report), "utf8")
            (game/"training.jsonl").write_text(
                "".join(compact(row)+"\n" for row in rows), "utf8")
            (game/"agent.jsonl").write_text("", "utf8")
            output = root/"archive"
            build([game], output)
            manifest = json.loads((output/"manifest.json").read_bytes())
            self.assertEqual(manifest["counts"]["states"], 1)
            self.assertEqual(manifest["counts"]["forced"], 1)
            self.assertEqual(manifest["role"], "value/opponent-pool")
            groups = list(mcp_examples(output))
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0][0], "validation")
            self.assertEqual(groups[0][1], "mcp")
            self.assertIsNone(groups[0][2][0][1])

    def test_rejects_hidden_opponent_information(self):
        report, rows = mcp_fixture()
        rows = deepcopy(rows)
        rows[0]["observation"]["entities"].append(
            dict(kind="hand_card", side="opponent", ref="opponent/hand_card/0",
                 features={}, card_id=1))
        with TemporaryDirectory() as tmp:
            game = Path(tmp)/"test-game"
            game.mkdir()
            (game/"report.json").write_text(compact(report), "utf8")
            (game/"training.jsonl").write_text(compact(rows[0])+"\n", "utf8")
            (game/"agent.jsonl").write_text("", "utf8")
            with self.assertRaisesRegex(ValueError, "hidden hand"):
                build([game], Path(tmp)/"archive")


if __name__ == "__main__":
    unittest.main()
