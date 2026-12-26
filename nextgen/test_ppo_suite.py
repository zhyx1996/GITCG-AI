import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from .ppo_suite import compare
from unittest.mock import patch
import random
import torch

from .ppo_suite import (DECKS, DeckPool, evaluation_jobs, plan_decks, rollout,
                        eval_play, values_for, seats, retry_jobs)

from .ppo_suite import arrange_cards, gae_advantages


class PpoSuiteTest(unittest.TestCase):
    def test_openshen_pool(self):
        from collections import Counter
        from .ppo_suite import training_pool, OPPONENTS
        self.assertEqual(training_pool(256, False), OPPONENTS)
        self.assertEqual(Counter(training_pool(256, True)),
                         dict(expert=103, history=64, recent=38, openshen=38, dstcg=13))
        decks = plan_decks(random.Random(42), DeckPool(), "openshen", 0)
        self.assertNotEqual(sorted(decks[0]["characters"]), sorted(decks[1]["characters"]))

    def test_arrangement_is_stable_and_seat_specific(self):
        deck = dict(cards=[1, 2, 3, 4], id="test")
        first = arrange_cards(deck, 7, 0)
        self.assertEqual(first, arrange_cards(deck, 7, 0))
        self.assertEqual(sorted(first["cards"]), [1, 2, 3, 4])

    def test_gae_uses_terminal_outcome(self):
        result = gae_advantages([.2, .4], 1.)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(value > 0 for value in result))



    def test_both_seats(self):
        learner, rival = DECKS["iansan"], DECKS["raiden"]
        for seat in (0, 1):
            for opponent in ("rule", "expert", "dstcg"):
                names, decks = seats(1, opponent, seat, learner, rival)
                self.assertEqual(names[seat], "transformer")
                self.assertEqual(names[1-seat], opponent)
                self.assertEqual(decks[seat]["id"], "iansan")
                self.assertEqual(decks[1-seat]["id"], "raiden")
                report = dict(agents=names, decks=[d["id"] for d in decks],
                              winner=seat, steps=10, rounds=2)
                with patch("nextgen.ppo_suite.match", return_value=(report, [])) as m:
                    self.assertTrue(eval_play((1,opponent,seat,learner,rival,"a"))["won"])
                    self.assertEqual(m.call_args.args[:2], (names,decks))
                    rollout((1,opponent,seat,None,"a",[learner,rival]))
                    self.assertEqual(m.call_args.args[:2], (names,decks))
                    self.assertEqual(m.call_args.kwargs["learner"], seat)

    def test_history(self):
        for seat in (0,1):
            report = dict(agents=["transformer"]*2, decks=["a","a"], winner=None)
            with patch("nextgen.ppo_suite.match", return_value=(report, [])) as m:
                rollout((11,"transformer",seat,"old","new",[DECKS["iansan"]]*2))
                kwargs = m.call_args.kwargs
                self.assertEqual((kwargs["learner"],kwargs["rival"],kwargs["checkpoint"]),
                                 (seat,"old","new"))
                self.assertFalse(kwargs.get("selfplay"))

    def test_decks(self):
        pool = DeckPool()
        a,b = plan_decks(random.Random(2),pool,"expert",9)
        self.assertEqual(a,b)
        jobs = evaluation_jobs(pool,"a",2,24,True)
        self.assertEqual(len(jobs),312)
        for left,right in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(left[:2]+left[3:],right[:2]+right[3:])
            self.assertEqual((left[2],right[2]),(0,1))
        cards = [1]*10 + [2]*10
        shuffled = arrange_cards(dict(cards=cards),7,0)["cards"]
        self.assertGreater(sum(x != y for x,y in zip(shuffled,shuffled[1:])),1)

    def test_value_and_behavior(self):
        def model():
            return torch.zeros(1,2), torch.zeros(1), None
        with patch("nextgen.ppo_suite.batch",return_value={}):
            rows = [dict(chosen=0,old_logp=-.693147)]
            self.assertEqual(values_for(model,rows,None,"cpu"),[.5])
            rows[0]["old_logp"] = -2.
            with self.assertRaisesRegex(Exception,"behavior mismatch"):
                values_for(model,rows,None,"cpu")

    def test_retry_keeps_order(self):
        class Pool:
            map = staticmethod(map)
        def play(job):
            return dict(engine_error=job[0]==1, error="selected dice mismatch", seed=job[0])
        rows = retry_jobs(Pool(),[(1,),(2,)],play)
        self.assertEqual([r["retry"] for r in rows],[1,0])
        self.assertEqual(rows[0]["engine_retries"], ["selected dice mismatch"])
        self.assertEqual(rows[1]["engine_retries"], [])

    def test_retry_swaps_seat_after_engine_failure(self):
        class Pool:
            map = staticmethod(map)
        seen = []
        def play(job):
            seen.append(job)
            return dict(engine_error=job[0] == 7, error="engine", seat=job[2])
        rows = retry_jobs(Pool(), [(7,"rule",1,None,None,None)], play)
        self.assertEqual([row[2] for row in seen], [1,0])
        self.assertEqual(rows[0]["seat"], 0)
        self.assertEqual(rows[0]["retry"], 1)

    def test_retryable_errors_survive_match_list_repr(self):
        from .ppo_suite import retryable_engine_error
        # Exact shape observed in Kaggle online-04 batch 23.
        wrapped = RuntimeError(
            "[\"{'error': 'Error: Script execution timed out after 3000ms', "
            "'at': ['Error: Script execution timed out after 3000ms', "
            "'    at Script.runInContext (node:vm:149:12)']}\""
            ", (0, 'Selected dice doesn\\'t meet requirement:\\n"
            "Required: {\\\"0\\\":2,\\\"5\\\":1}, selected: []\\n')]"
        )
        self.assertIn("Script execution timed out after 3000ms", str(wrapped))
        self.assertIn("Selected dice doesn", str(wrapped))
        result = retryable_engine_error(wrapped)
        self.assertEqual(result, str(wrapped))
        self.assertEqual(retryable_engine_error(RuntimeError("invalid int32: NaN")),
                         "invalid int32: NaN")

    def test_unknown_errors_are_not_swallowed(self):
        from .ppo_suite import retryable_engine_error
        for error in (RuntimeError("invalid action"), ValueError("ordinary bug"),
                      RuntimeError("non-finite PPO loss"), RuntimeError("missing model file")):
            self.assertIsNone(retryable_engine_error(error))

    def test_worker_timeout_is_terminated_on_close(self):
        import time
        from unittest.mock import patch
        from agents.adapters import Script
        script = Script.__new__(Script)
        script.worker = __import__('subprocess').Popen(
            ['node', '-e', 'setInterval(()=>{},1000)'], stdin=__import__('subprocess').PIPE,
            stdout=__import__('subprocess').PIPE, text=True)
        started = time.monotonic()
        script.close()
        self.assertLess(time.monotonic() - started, 3.5)
        self.assertIsNotNone(script.worker.poll())

    def test_rollout_recovers_known_simulator_errors(self):
        learner, rival = DECKS["iansan"], DECKS["raiden"]
        with patch("nextgen.ppo_suite.match",
                   side_effect=RuntimeError("Selected dice doesn't meet requirement")):
            result = rollout((100,"rule",0,None,"checkpoint",[learner,rival]))
        self.assertTrue(result["engine_error"])
        self.assertIn("Selected dice doesn't meet requirement", result["error"])



    def test_paired_retries(self):
        class Pool:
            map = staticmethod(map)

        def play(job):
            seed, opponent, seat, _, _, cp = job
            if seed == 10 and cp == "new" and opponent == "expert" and seat == 1:
                return dict(engine_error=True)
            return dict(opponent=opponent, won=seed > 10, seed=seed, seat=seat)

        def jobs(cp):
            return [(10, opp, seat, None, None, cp)
                    for opp in ("expert","expert-mirror","rule","dstcg") for seat in (0,1)]

        with TemporaryDirectory() as tmp, patch("nextgen.ppo_suite.eval_play", play):
            root = Path(tmp)
            first = root/"baseline.json"
            second = root/"batch-001"/"evaluation.json"
            second.parent.mkdir()
            baseline = compare(Pool(), jobs("old"), [], first)
            history = [dict(label="initial",checkpoint="old",**baseline)]
            result = compare(Pool(), jobs("new"), history, second)
            self.assertEqual(result["expert"]["wins"],2)
            self.assertEqual(history[0]["expert"]["wins"],2)
            self.assertEqual(json.loads(first.read_text()),json.loads(second.read_text()))
            self.assertEqual(result["rule"]["wins"],0)


if __name__ == "__main__":
    unittest.main()
