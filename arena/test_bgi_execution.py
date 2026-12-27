import unittest
from types import SimpleNamespace
from unittest.mock import patch
from .bgi_execution import Execution

class ExecutionTest(unittest.TestCase):
    def setUp(self):
        self.b=SimpleNamespace(raw={'viewer':1},fields={1:{}},action_history=[],seq=7)
        self.x=Execution()
        self.x.reset(self.b)
        self.row={'_capture_meta':dict(seq=7,round=1,protocol_phase='action',warnings=[]),
                  'global':dict(own_turn=True),
                  'entities':[dict(ref='self/character/0',side='self',kind='character',features={'alive':1})]}
        self.x.publish(self.row,dict(verb='end_round'))
        self.key=self.x.current()['id']

    def test_claim(self):
        self.assertFalse(self.x.claim('stale'))
        self.assertTrue(self.x.claim(self.key))
        self.assertFalse(self.x.claim(self.key))
        self.b.action_history.append(dict(type='pass',controller_id=2))
        self.x.observe(dict(winner=None))
        self.assertIsNone(self.x.confirmed)
        self.b.action_history.append(dict(type='pass',controller_id=1))
        self.x.observe(dict(winner=None))
        self.assertEqual(self.x.confirmed,self.key)
        self.assertIsNone(self.x.pending)

    def test_expired(self):
        with patch('arena.bgi_execution.time.monotonic',return_value=self.x.created+21):
            self.assertFalse(self.x.claim(self.key))

    def test_gap(self):
        self.x.claim(self.key)
        self.x.observe(dict(winner=None,skipped_numbers=[8]))
        self.assertTrue(self.x.stopped)

    def test_new_game(self):
        self.x.reset(self.b)
        self.assertTrue(self.x.stopped)
        self.assertFalse(self.x.claim(self.key))

    def test_changed_sequence(self):
        self.b.seq += 1
        self.assertFalse(self.x.claim(self.key))
