import tempfile
import unittest
from pathlib import Path
from agents.adapters import DECKS
from arena.match import match

class BetterGIRuntimeTests(unittest.TestCase):
    def test_strategy_can_play(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = match(
                ["bettergi", "rule"],
                [{**DECKS["bench"], "id": "bettergi:雷神柯莱刻晴", "characters": [1407, 1701, 1403]}, DECKS["bench"]],
                8127,
                Path(tmp) / "match",
                strategies=["雷神柯莱刻晴", None],
            )
        self.assertEqual(report["agents"], ["bettergi", "rule"])
        self.assertGreater(report["steps"], 0)

if __name__ == "__main__":
    unittest.main()
