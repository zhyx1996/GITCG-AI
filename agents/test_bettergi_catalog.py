import unittest
from pathlib import Path
from agents.bettergi_catalog import load_strategies, parse_strategy

class BetterGIStrategyTests(unittest.TestCase):
    def test_all_imported_text_strategies_parse(self):
        strategies = load_strategies()
        self.assertEqual(len(strategies), 11)
        self.assertTrue(all(s.characters and s.moves for s in strategies.values()))

    def test_recommended_strategy_keeps_order(self):
        strategy = load_strategies()["雷神柯莱刻晴"]
        self.assertEqual(strategy.characters, ("雷神", "柯莱", "刻晴"))
        self.assertEqual(strategy.moves[0].skill, 3)
        self.assertGreaterEqual(len(strategy.moves), 5)
        self.assertTrue(strategy.share_code)

if __name__ == "__main__":
    unittest.main()
