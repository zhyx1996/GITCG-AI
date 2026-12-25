import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from arena.gcg_live import convert
from arena.gcg_live import run
from arena.test_protocol_input import duel as protocol_duel


class GcgLive(unittest.TestCase):
    def test_wrapped_gcg_message_to_visible_input(self):
        raw, context, visible = convert({"retcode": 0, "duel": protocol_duel(1)["duel"]})
        self.assertEqual(raw["schema"], "gcg-raw-v1")
        self.assertEqual(context["schema"], "gcg-context-v1")
        self.assertEqual(visible["schema"], "visible-v1")
        self.assertFalse([item for item in visible["opponent"] if item["kind"] == "hand_card"])
        self.assertEqual(context["opponent"]["dice"], [2, 3, 4])
        self.assertNotIn("dice_cryo", visible["opponent"][0]["features"])

    def test_waits_for_appended_snapshot_and_writes_both_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "snapshots.jsonl"
            source.touch()
            context_path = root / "context.jsonl"
            visible_path = root / "visible.jsonl"
            stop = threading.Event()
            thread = threading.Thread(
                target=run,
                args=(source, context_path, visible_path, 0.01, stop),
                daemon=True,
            )
            thread.start()
            time.sleep(0.05)
            with source.open("a", encoding="utf-8") as output:
                output.write(json.dumps({"retcode": 0, "duel": protocol_duel(1)["duel"]}) + "\n")
            deadline = time.monotonic() + 2
            while thread.is_alive() and time.monotonic() < deadline:
                if (visible_path.exists() and visible_path.stat().st_size > 0
                        and context_path.exists() and context_path.stat().st_size > 0):
                    break
                time.sleep(0.01)
            stop.set()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertTrue(visible_path.exists())
            self.assertEqual(json.loads(visible_path.read_text(encoding="utf-8"))["schema"], "visible-v1")
            self.assertEqual(json.loads(context_path.read_text(encoding="utf-8"))["context"]["schema"], "gcg-context-v1")

    def test_real_v73_start_snapshot_end_to_end(self):
        sample = (
            Path(__file__).resolve().parents[2]
            / "research"
            / "GGScanner"
            / "sampler"
            / "gcg_live"
            / "player-snapshots.jsonl"
        )
        if not sample.exists():
            self.skipTest("local GGScanner capture sample is unavailable")
        record = json.loads(sample.read_text(encoding="utf-8").splitlines()[0])
        _, visible_context, visible = convert(record)
        self.assertEqual(visible_context["phase"], "start")
        self.assertEqual(
            [item["card_id"] for item in visible_context["self"]["characters"]],
            [1407, 1701, 1403],
        )
        self.assertEqual(
            [item["card_id"] for item in visible_context["opponent"]["characters"]],
            [1211, 1217, 1711],
        )
        self.assertFalse(
            [item for item in visible["opponent"] if item["kind"] == "hand_card"]
        )
        self.assertEqual(
            [item["card_id"] for item in visible["opponent"] if item["kind"] == "character"],
            [1211, 1217, 1711],
        )
        self.assertFalse(
            [key for key in visible["opponent"][0]["features"]
             if key.startswith("dice_") and key != "dice_count"]
        )


if __name__ == "__main__":
    unittest.main()
