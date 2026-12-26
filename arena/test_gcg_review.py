import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from arena.gcg_review import audit
from arena.gcg_service import Board, sequence_evidence
from arena.test_protocol_input import duel


class ReviewTest(unittest.TestCase):
    def test_evidence(self):
        row = dict(server_seq=4, msg_pack_list=[], preceding_notifications=[
            [8660, 1], [8660, 1], [1904, 2], [8660, 4], [8660, 0], [8660, 3]])
        self.assertEqual(sequence_evidence(row, 0),
                         dict(challenge=[1, 3], heartbeat=[2], unresolved=1))
        board = Board()
        board.feed(duel(1))
        self.assertEqual(board.feed(row)['skipped_numbers'], 1)
        row.update(server_seq=6, preceding_notifications=[[8660, 5]])
        self.assertEqual(board.feed(row)['skipped_numbers'], 1)

    def test_timing_and_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'game.jsonl'
            first = (json.dumps(duel(1))+'\n').encode()
            path.write_bytes(first+b'{"server_seq":2,"msg_pack_list":[]}\n'
                             b'{"server_seq":2,"msg_pack_list":[]}\nbad\n'+first)
            path.with_suffix('.times.jsonl').write_text(json.dumps(dict(
                end=len(first), sha256=hashlib.sha256(first).hexdigest(), read_ms=3200)))
            report = audit(path, None, 1000)
            frames = report['frames']
            self.assertEqual(frames[0]['video_seconds'], 2.2)
            self.assertIn('sequence_gap', frames[1]['issues'])
            self.assertIn('duplicate_or_out_of_order', frames[2]['issues'])
            self.assertEqual(report['counts']['errors'], 1)
            self.assertEqual(frames[-1]['segment'], 2)
            self.assertIsNone(frames[-1]['read_ms'])
