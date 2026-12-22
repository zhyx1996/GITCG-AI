import unittest

from agents.adapters import DECKS
from .evaluate import shuffled_deck


class EvaluateTest(unittest.TestCase):
    def test_deck_shuffle_is_stable_and_seed_sensitive(self):
        original = list(DECKS["raiden"]["cards"])
        first = shuffled_deck("raiden", 99300, 0)
        same = shuffled_deck("raiden", 99300, 0)
        other_seat = shuffled_deck("raiden", 99300, 1)
        other_seed = shuffled_deck("raiden", 99301, 0)
        self.assertEqual(first["cards"], same["cards"])
        self.assertNotEqual(first["cards"], other_seat["cards"])
        self.assertNotEqual(first["cards"], other_seed["cards"])
        self.assertEqual(DECKS["raiden"]["cards"], original)
        self.assertEqual(sorted(first["cards"]), sorted(original))


if __name__ == "__main__":
    unittest.main()
