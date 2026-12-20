import unittest
from unittest.mock import patch

from .bettergi_catalog import BetterGIStrategy, PlannedMove
from .bettergi_runtime import BetterGIStrategyBot


class BetterGIRuntimeTest(unittest.TestCase):
    def test_unavailable_switch_does_not_skip_current_instruction(self):
        strategy = BetterGIStrategy(
            "测试",
            ("刻晴", "雷电将军"),
            (PlannedMove("刻晴", 2), PlannedMove("雷电将军", 2)),
            "test",
        )
        row = {
            "entities": [{
                "side": "self",
                "kind": "character",
                "card_id": 1407,
                "features": {"active": True, "energy": 0, "max_energy": 2},
            }],
            "legal_actions": [
                {"verb": "end_round"},
                {"verb": "use_skill", "action_id": "/123"},
            ],
        }
        with (
            patch("agents.bettergi_runtime.desc", return_value="雷电将军 测试"),
            patch("agents.adapters.board", return_value={"characters": [{"id": 1407}]}),
            patch("agents.bettergi_runtime.links", return_value=({"123": "元素战技"}, {})),
        ):
            action, reason = BetterGIStrategyBot(strategy).choose(row)
        self.assertEqual(action, 0)
        self.assertTrue(reason.endswith("/结束回合"))


if __name__ == "__main__":
    unittest.main()
