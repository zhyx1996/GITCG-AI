from unittest import TestCase
from .play import Table


class PlaySession(TestCase):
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
