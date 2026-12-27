import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import recording as rec


class RecordingTest(unittest.TestCase):
    def test_opt_out(self):
        with TemporaryDirectory() as tmp, patch.object(rec,"DISABLED",Path(tmp)/"disabled"):
            a = rec.GameArchive(None,root=Path(tmp))
            self.assertTrue(rec.enabled())
            rec.configure(False)
            a.before(None,dict(duel={}))
            self.assertIsNone(a.folder)
            rec.configure(True)
            a.before(None,dict(duel={}))
            self.assertTrue(a.folder.is_dir())

    def test_export(self):
        with TemporaryDirectory() as tmp, patch.object(rec,"enabled",return_value=True):
            root = Path(tmp)
            for auto,gap in [(False,0),(False,1),(True,0)]:
                a = rec.GameArchive(None,auto,root/"game-records")
                a.before(None,dict(duel={}))
                a.samples.append(dict(phase="action",provenance={},chosen=0,legal_actions=[{},{}]))
                folder = a.folder
                state = dict(seq=2,visible=dict(state=dict(round=2)),warnings=[],
                             skipped_numbers=gap,viewer=2,winner=None)
                a.after(state)
                self.assertFalse((folder/"report.json").exists())
                a.after(dict(state,winner=1,seq=3))
                report = json.loads((folder/"report.json").read_bytes())
                self.assertEqual(report["samples"],1-gap)
            rows = list(rec.training_rows(root))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["outcome"],0)
