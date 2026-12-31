from unittest import TestCase
from .play import Table


class PlaySession(TestCase):
    def test_first_action_after_preparation(self):
        from baseline.baseline import Baseline
        from .match import CreateParam, DeckPool, RULES, opening_game
        from .play import PRESETS

        class Observer(Baseline):
            def on_action(self, req):
                actions.append(self.seat)
                return super().on_action(req)

        for first in (0, 1):
            actions, errors = [], []
            params = CreateParam(*(DeckPool.to_deck(PRESETS[key]) for key in ("moonbloom", "kaveh")), version=RULES)
            game = opening_game(params, first)
            for seat in (0, 1):
                game.set_player(seat, Observer(seat, [], errors))
            game.start()
            for step in range(40):
                if actions or not game.is_running():
                    break
                game.step()
            self.assertFalse(errors)
            self.assertEqual(actions[:1], [first])

    def test_poll_retry_and_resume(self):
        table = Table()
        table.events.put(dict(notify=dict(state=dict(roundNumber=2))))
        table.events.put(dict(serial=1, rpc={}))
        table.waiting = (1, "switchHands")
        first = table.poll(0)
        self.assertEqual(first, table.poll(0))
        self.assertEqual(table.poll(1)["serial"], 1)
        saved = table.resume()
        self.assertEqual(saved["state"]["roundNumber"], 2)
        self.assertEqual(saved["pending"]["serial"], 1)
        response = dict(serial=1, response={"$case":"switchHands", "value":{}})
        table.submit(response)
        table.submit(response)
        self.assertEqual(table.answers.qsize(), 1)
        self.assertEqual(table.resume()["pending"], {})
        with self.assertRaises(ValueError):
            table.submit(dict(serial=1,response={"$case":"action","value":{}}))
        with self.assertRaises(ValueError):
            table.poll(0)
