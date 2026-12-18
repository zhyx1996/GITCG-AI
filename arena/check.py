"""CPU-only integration probe. Does not collect training episodes."""
from collections import Counter
import json
import random

import torch
from gitcg import CreateParam, Game, GameStatus, low_level
from baseline.baseline import Baseline, ENGINE
from bridge import require
from nextgen.features import fixture, from_game
from nextgen.catalog import Catalog, RULES
from nextgen.policy import Policy
from nextgen.smoke import Agent
from .pool import DeckPool, OpponentPool, DATA


def summary():
    changes = Counter()
    for seed in (1729, 1730):
        for r in from_game(fixture(seed)):
            if "next_public_count" in r:
                current = next(e["features"]["hand_count"] for e in r["entities"] if e["ref"] == "opponent")
                changes[r["next_public_count"] - current] += 1
    return dict(count=sum(changes.values()), same=changes[0], changes=dict(changes))


class ProbeAgent(Agent):
    legend_offers = 0

    def on_action(self, req):
        self.legend_offers += sum(a.validity == 0 and any(p.type == 10 and p.count for p in a.required_cost)
                                  for a in req.action)
        return super().on_action(req)


class Rule(Baseline):
    def record(self, kind, chosen, **data):
        pass


def match(seed, decks, policies, store):
    require(low_level.version() == ENGINE, "wrong simulator")
    cp = CreateParam(*(DeckPool.to_deck(row) for row in decks), version=RULES)
    cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, seed)
    # Leave shuffling to Piovium, including guaranteed starting cards.
    game = Game(create_param=cp)
    players, errors = [], []
    for seat, policy in enumerate(policies):
        p = Rule(seat, None, errors) if policy is None else ProbeAgent(
            seat, errors, policy, store, torch.Generator().manual_seed(2*seed+seat))
        game.set_player(seat, p)
        players.append(p)
    game.start()
    for _ in range(1024):
        if errors or not game.is_running():
            break
        game.step()
    require(not errors, str(errors))
    if game.status() == GameStatus.ABORTED:
        raise RuntimeError(game.error())
    require(game.status() == GameStatus.FINISHED, "unfinished match")
    return dict(status=game.status().name, rounds=game.round_number(), io_errors=len(errors),
                policy_decisions=sum(sum(p.played.values()) for p in players if isinstance(p, Agent)),
                legal_legend_offers=sum(p.legend_offers for p in players if isinstance(p, ProbeAgent)))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    current = Policy().eval().requires_grad_(False)
    opponents = OpponentPool()
    opponents.add(0, current)  # disposable initialization clone, no optimization
    store = Catalog()
    rng = random.Random(42)
    all_teams = DeckPool(exclude={332004})
    recent = DeckPool(latest_only="6.3", exclude={332004})
    results = []
    for i, pair in enumerate((recent.pair(rng), all_teams.pair(rng), recent.pair(rng))):
        name, opponent = opponents.draw(current, rng)
        for j in range(2):
            decks = pair if not j else pair[::-1]
            policies = [current, opponent] if not j else [opponent, current]
            info = dict(seed=840+i, swap=bool(j), decks=[r["id"] for r in decks], opponent=name)
            try:
                info.update(match(840+i, decks, policies, store))
            except Exception as exc:
                info.update(status="FAILED", error=str(exc))
            results.append(info)
            print(info, flush=True)
    report = dict(hand_count=summary(), weights=opponents.weights, snapshot="temporary random init",
                  excluded=sorted(all_teams.exclude), eligible_decks=sum(map(len, all_teams.teams.values())),
                  eligible_rosters=len(all_teams.teams), unknown_definitions=sorted(store.missing), matches=results)
    output = DATA.parents[2] / "runs" / "arena"
    output.mkdir(parents=True, exist_ok=True)
    (output/"checks.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    require(all(m["status"] == "FINISHED" for m in results), "some probes failed")


if __name__ == "__main__":
    main()
