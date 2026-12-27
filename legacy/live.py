"""Exercise predictions through gitcg. No trajectories are retained for this game."""
from collections import Counter
from importlib.metadata import version

from gitcg import ActionResponse, CreateParam, Deck, Game, GameStatus, low_level
from baseline.baseline import Baseline, CHARACTERS, CARDS, ENGINE, RULES, player_view, proto_dict
from bridge import encode_view, require, response_for
from .policy import collate


class PolicyPlayer(Baseline):
    def __init__(self, seat, errors, model, vocab):
        super().__init__(seat, None, errors)
        self.model, self.vocab = model, vocab
        self.decisions = Counter()

    def record(self, kind, chosen, **data):
        # Non-action decisions use the fixture's deterministic rule callbacks.
        pass

    def on_action(self, req):
        candidates = []
        for i, action in enumerate(req.action):
            if action.validity == 0:
                raw = proto_dict(action)
                raw.pop("preview", None)
                candidates.append({"action": raw, "engine_index": i})
        try:
            row = encode_view(self.seat, player_view(self.latest, self.seat), candidates)
            idx, _, _ = self.model.choose(collate([row], self.vocab), greedy=True)
            j = idx.item()
            self.decisions[row["legal_actions"][j]["verb"]] += 1
            return ActionResponse(**response_for(candidates, j))
        except Exception as exc:
            # Python exceptions cannot propagate over the C callback boundary.
            self.errors.append((self.seat, repr(exc)))
            return ActionResponse()


def play(model, vocab, seed=1731):
    require(version("gitcg") == ENGINE and low_level.version() == ENGINE, "engine mismatch")
    cp = CreateParam(*(Deck(team, CARDS) for team in CHARACTERS), version=RULES)
    cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, seed)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0, 1)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1, 1)
    game = Game(create_param=cp)
    errors = []
    players = [PolicyPlayer(i, errors, model, vocab) for i in range(2)]
    for i, p in enumerate(players):
        game.set_player(i, p)
    game.start()
    for _ in range(1024):
        if errors or not game.is_running():
            break
        game.step()
    require(not errors, str(errors))
    if game.status() == GameStatus.ABORTED:
        raise RuntimeError(game.error())
    require(game.status() == GameStatus.FINISHED and all(p.decisions for p in players), "unfinished")
    return dict(seed=seed, status=game.status().name, rounds=game.round_number(),
                action_counts=dict(players[0].decisions + players[1].decisions), io_errors=len(errors))
