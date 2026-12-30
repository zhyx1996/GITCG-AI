import unittest
from unittest.mock import Mock
import torch
from .bgi_advisor import suggestion
from .desktop import review


class DashboardTest(unittest.TestCase):
    def test_advice(self):
        engine = Mock()
        engine.policy.batch_inputs.return_value = {}
        engine.policy.return_value = (torch.tensor([[0.,2.,1.,-2.]]),torch.tensor([0.]))
        meta = dict(seq=3,round=1)
        row = dict(_capture_meta=meta,entities=[],legal_actions=[dict(verb=x) for x in "abcd"])
        detail = {}
        selected = []
        suggestion(row,engine,{},selected,detail)
        self.assertEqual(detail,dict(top=["b","c","a"],value=.5))
        self.assertEqual(selected,[row["legal_actions"][1]])
        meta["skipped_numbers"] = 1
        self.assertIn("暂停",suggestion(row,engine,{}))
        engine.policy.assert_called_once()

    def test_review_path(self):
        with self.assertRaises(ValueError):
            review("../bad")


class OverlayTest(unittest.TestCase):
    def test_empty_and_stopped(self):
        from .overlay import summary
        self.assertEqual(summary({})[2:], ("",""))
        data = dict(execution=True, detail=dict(top=["first","second","third"],value=.712))
        self.assertEqual(summary(data),("NPC 单局","first","2  second   3  third","胜率估计 71.2%"))
        self.assertEqual(summary(dict(data,pending=True))[2:],("",""))
        self.assertEqual(summary(dict(data,stopped=True))[2:],("",""))

    def test_missing_group(self):
        from unittest.mock import patch
        from .desktop import action
        with patch("arena.bgi_launcher.detect"), patch("arena.bgi_launcher.inspect_install",
                return_value=(None,Mock(),0,"install",False)),patch("arena.desktop.subprocess.Popen") as start:
            self.assertIn("未启动",action("pve-0"))
            start.assert_not_called()

    def test_explicit_mode(self):
        from unittest.mock import patch, mock_open
        from pathlib import Path
        from .desktop import action
        with patch("arena.bgi_launcher.detect",return_value=Path("BetterGI.exe")), patch("arena.bgi_launcher.inspect_install",
                return_value=(None,Mock(),0,"ready",True)), patch("arena.bgi_launcher.running",return_value=True),                 patch("arena.desktop.fetch",return_value={}),patch("arena.desktop.children",{}),                 patch("arena.desktop.weights",[Path(__file__)]),patch("pathlib.Path.open",mock_open()),                 patch("arena.desktop.subprocess.Popen") as start:
            self.assertIn("手动运行",action("pve-0"))
            self.assertIn("--execute-pve",start.call_args.args[0])


class ProgressTest(unittest.TestCase):
    def test_latest_run_counts_completed_updates_only(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .desktop import training_progress
        with TemporaryDirectory() as tmp:
            for name in ("v33-hand-01", "v33-ppo-02", "v33-ppo-03", "v33-ppo-04"):
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / "environment.json").write_text('{"rounds":16}')
                self.assertEqual(training_progress(Path(tmp)), (name, 0, 4096))
                (folder / "metrics.json").write_text('[{"games":256}]')
                self.assertEqual(training_progress(Path(tmp)), (name, 256, 4096))
            (folder / "metrics.json").write_text('[')
            self.assertEqual(training_progress(Path(tmp)), (name, None, None))
