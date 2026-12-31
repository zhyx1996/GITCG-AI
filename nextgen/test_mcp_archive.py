from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .mcp_archive import build, compact, visible_observation
from .catalog import RULES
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
                  rules=RULES, winner=1, rounds=1, steps=3,
                  methods=[{"deck/skill": 1}, {"agent": 1}])
    return report, [row]


class McpArchiveTest(unittest.TestCase):
    def test_visible_details_and_privacy(self):
        obs = mcp_fixture()[1][0]["observation"]
        obs["entities"].append(dict(ref="self/hand_card/0", side="self", kind="hand_card",
                                    features=dict(slot=0)))
        obs["own_modifiers"] = [[dict(id=208, count=1)]]
        obs["card_details"] = {"self/hand_card/0": dict(mods=obs["own_modifiers"][0])}
        visible_observation(obs)
        for bad in (dict(card_details={"opponent/hand_card/0": dict(mods=[])}),
                    dict(own_modifiers=[[]]), dict(own_modifiers=[[dict(id=208, count=float("nan"))]]),
                    dict(card_ledger=dict(cards=[[1, 321001, 2, 0, 0, 0]]))):
            with self.assertRaises(ValueError):
                visible_observation(dict(obs, **bad))

    def test_resume_uses_frozen_bc(self):
        from .local_bc import select_snapshot
        from hashlib import sha256
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"local"
            source.mkdir()
            with self.assertRaises(ValueError):
                select_snapshot(root, root/"parent", source)
            snapshot = root/"mcp-bc.json.z"
            snapshot.write_bytes(b"old")
            (root/"environment.json").write_text(json.dumps(dict(mcp_source=sha256(b"old").hexdigest())))
            (source/snapshot.name).write_bytes(b"new")
            self.assertEqual(select_snapshot(root, root/"parent", source), snapshot)
            snapshot.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                select_snapshot(root, root/"parent", source)

    def test_short_expert_tail(self):
        import zlib
        from unittest.mock import patch
        from .ppo_bc import ExpertBatches
        sampler = ExpertBatches.__new__(ExpertBatches)
        sampler.reset(5)
        sampler.queue = [dict(teacher_agent="expert")]
        sampler.mcp_rows, sampler.mcp_count = ["mcp"], 0
        raw = zlib.compress(json.dumps(sampler.queue*9).encode())
        with patch.object(Path, "read_bytes", return_value=raw):
            for _ in range(4):
                group = sampler.sample_rows()
                self.assertEqual((len(group), group.count("mcp")), (32, 4))
        self.assertEqual(sampler.mcp_count, 16)
        sampler.human_count = 0
        sampler.human_rows = ["human"]
        sampler.queue = [dict(teacher_agent="expert")]*28
        group = sampler.sample_rows()
        self.assertEqual((len(group), group.count("human"), group.count("mcp")), (32,1,3))
        self.assertEqual((sampler.human_count, sampler.mcp_count), (1,19))
        sampler.human_slots = 3
        sampler.human_rows = ["h1","h2","h3"]
        sampler.queue = [dict(teacher_agent="expert")]*28
        group = sampler.sample_rows()
        self.assertEqual(len(group), 32)
        self.assertCountEqual(group[-4:], ["h1","h2","h3","mcp"])
        self.assertEqual((sampler.human_count, sampler.mcp_count), (4,20))

    def test_rejects_other_rules(self):
        report, rows = mcp_fixture()
        report["rules"] = "v7.2.0" if RULES == "v7.3.0" else "v7.3.0"
        with TemporaryDirectory() as tmp:
            game = Path(tmp)/"test-game"
            game.mkdir()
            (game/"report.json").write_text(compact(report), "utf8")
            (game/"training.jsonl").write_text(compact(rows[0])+"\n", "utf8")
            (game/"agent.jsonl").write_text("", "utf8")
            with self.assertRaisesRegex(ValueError, "wrong rules"):
                build([game], Path(tmp)/"archive")

    def test_build_and_read(self):
        report, rows = mcp_fixture()
        obs = rows[0]["observation"]
        obs["entities"].append(dict(kind="support", ref="self/support/0", side="self",
                                    card_id=322002, features=dict(slot=0)))
        obs.update(card_details={"self/support/0": dict(mods=[], per_round=True)}, own_modifiers=[])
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
            saved = json.loads((output/"candidates.jsonl").read_bytes())
            self.assertEqual(saved["card_details"], obs["card_details"])
            self.assertEqual(saved["own_modifiers"], [])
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
