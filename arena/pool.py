"""No optimizer or training data here. Models reside only in RAM."""
from collections import defaultdict, deque
from copy import deepcopy
import json
from pathlib import Path
import random

from gitcg import Deck
from bridge import require

DATA = Path(__file__).resolve().parents[1] / "data" / "arena" / "decks.jsonl"


class DeckPool:
    def __init__(self, path=DATA, *, exclude=frozenset(), latest_only=None):
        self.teams = defaultdict(list)
        self.exclude = frozenset(exclude)
        # Keep the source archive intact. Apply persistent tournament exclusions
        # to both absolute and relative references to the standard deck pool.
        retired = (set(DATA.with_name("retired.txt").read_text(encoding="ascii").splitlines())
                   if path.resolve() == DATA.resolve() else set())
        with path.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in retired:
                    continue
                if latest_only and row["latest"] != latest_only:
                    continue
                if self.exclude.intersection(row["characters"] + row["cards"]):
                    continue
                self.teams[tuple(sorted(row["characters"]))].append(row)
        require(len(self.teams) >= 2, "not enough distinct rosters")

    def pair(self, rng):
        # First sample rosters, then variants, so popular teams do not dominate.
        teams = rng.sample(sorted(self.teams), 2)
        return [rng.choice(self.teams[key]) for key in teams]

    @staticmethod
    def to_deck(row):
        return Deck(list(row["characters"]), list(row["cards"]))


class OpponentPool:
    """Snapshot explicitly at a training boundary. Never load arbitrary checkpoints."""
    def __init__(self, capacity=8, weights=(.5, .3, .2)):
        require(type(capacity) is int and capacity > 0, "invalid capacity")
        require(len(weights) == 3 and all(0 <= w <= 1 for w in weights) and sum(weights) > 0,
                "expected nonnegative weights for current, frozen, rule")
        self.history = deque(maxlen=capacity)
        self.weights = weights

    @staticmethod
    def freeze(policy):
        return deepcopy(policy).cpu().eval().requires_grad_(False)

    def add(self, step, policy):
        require(type(step) is int and step >= 0 and (not self.history or step > self.history[-1][0]),
                "snapshot steps must increase")
        self.history.append((step, self.freeze(policy)))

    def draw(self, current, rng: random.Random):
        now, old, rule = self.weights
        if not self.history:
            now, old = now + old, 0.
        kind = rng.choices(("current", "history", "rule"), weights=(now, old, rule), k=1)[0]
        if kind == "rule":
            return "rule", None
        if kind == "current":
            return "current", self.freeze(current)
        step, policy = rng.choice(self.history)
        return f"history/{step}", policy
