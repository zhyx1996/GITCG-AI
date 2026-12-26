"""Piovium fixed-seed, player-view baseline. No trained model is used."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from google.protobuf.json_format import MessageToDict
from gitcg import (
    ActionResponse, ChooseActiveResponse, CreateParam, Deck, Game, GameStatus,
    Player, RerollDiceResponse, SelectCardResponse, SelectOptionResponse,
    SwitchHandsResponse, low_level,
)

ENGINE = "0.23.0"
import os
RULES = os.environ.get("GITCG_RULES", "v7.2.0")
if RULES not in ("v7.2.0", "v7.3.0"):
    raise ValueError("unsupported GITCG_RULES")
PROTOCOL = "piovium-trace-v1"
# Known starter characters and shared, unrestricted support/food/event cards.
CHARACTERS = [[1411, 1510, 2103], [1609, 2203, 1608]]
CARDS = [321002, 321004, 321005, 321006, 322001, 322002, 322003, 322004,
         332001, 332002, 332003, 333001, 333002, 333003, 333004] * 2

def proto_dict(message):
    return MessageToDict(message, preserving_proto_field_name=True,
                         use_integers_for_enums=True)

def player_view(state, seat):
    obs = proto_dict(state)
    for key, p in enumerate(obs["player"]):
        pile = p.pop("pile_card", [])
        p["pile_count"] = len(pile)
        if key != seat:
            p["hand_count"] = len(p.pop("hand_card", []))
            p["dice_count"] = len(p.pop("dice", []))
            p.pop("initiative_skill", None)
    return obs

class Baseline(Player):
    def __init__(self, seat, trace, errors):
        self.seat, self.trace, self.errors = seat, trace, errors
        self.latest = None

    def on_notify(self, notification):
        self.latest = notification.state

    def on_io_error(self, error_msg):
        self.errors.append((self.seat, error_msg))

    def record(self, kind, chosen, **data):
        self.trace.append(dict(seat=self.seat, kind=kind, chosen=chosen,
                               observation=player_view(self.latest, self.seat), **data))

    def on_choose_active(self, req):
        chosen = req.candidate_ids[0]
        self.record("choose_active", chosen, candidates=list(req.candidate_ids))
        return ChooseActiveResponse(active_character_id=chosen)

    def on_reroll_dice(self, req):
        self.record("reroll_dice", [])
        return RerollDiceResponse()

    def on_select_card(self, req):
        chosen = req.candidate_definition_ids[0]
        self.record("select_card", chosen, candidates=list(req.candidate_definition_ids))
        return SelectCardResponse(selected_definition_id=chosen)

    def on_select_option(self, req):
        self.record("select_option", 0, request=proto_dict(req))
        return SelectOptionResponse(selected_index=0)

    def on_switch_hands(self, req):
        self.record("switch_hands", [])
        return SwitchHandsResponse()

    def on_action(self, req):
        legal, choices = [], []
        priorities = {"use_skill": 0, "play_card": 1, "declare_end": 2}
        for i, act in enumerate(req.action):
            if act.validity != 0:
                continue
            # Exclude preview (simulated future states), not observable inputs.
            a = proto_dict(act)
            a.pop("preview", None)
            legal.append({"engine_index": i, "action": a})
            kind = act.WhichOneof("action")
            if kind in priorities:
                payment = list(act.auto_selected_dice)
                if len(payment) == sum(x.count for x in act.required_cost if 0 <= x.type <= 8):
                    energy = sum(x.count for x in act.required_cost if x.type == 9)
                    choices.append((priorities[kind], -energy, -len(payment),
                                    i, len(legal) - 1, payment))
        if not choices:
            raise RuntimeError("no payable baseline move (expected declare_end)")
        _, _, _, i, j, payment = min(choices)
        self.record("action", j, candidates=legal, chosen_engine_index=i, used_dice=payment)
        return ActionResponse(chosen_action_index=i, used_dice=payment)

def run(seed):
    trace, errors = [], []
    p = CreateParam(Deck(CHARACTERS[0], CARDS), Deck(CHARACTERS[1], CARDS), version=RULES)
    p.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, seed)
    p.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0, 1)
    p.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1, 1)
    game = Game(create_param=p)
    for seat in (0, 1):
        game.set_player(seat, Baseline(seat, trace, errors))
    game.start()
    steps = 0
    while game.is_running() and steps < 1024:
        game.step()
        steps += 1
    assert not errors, errors
    assert game.status() == GameStatus.FINISHED, (
        game.error() if game.status() == GameStatus.ABORTED else game.status()
    )
    turns = [row for row in trace if row["kind"] == "action"]
    assert turns
    for row in turns:
        c = row["candidates"][row["chosen"]]
        assert row["chosen_engine_index"] == c["engine_index"]
        assert c["action"].get("validity", 0) == 0
        other = row["observation"]["player"][1 - row["seat"]]
        assert not {"hand_card", "dice", "pile_card", "initiative_skill"} & other.keys()
    return dict(schema=PROTOCOL, package=ENGINE, engine=low_level.version(),
                rules=RULES, seed=seed, shuffle=False, winner=game.winner(), rounds=game.round_number(),
                steps=steps, action_count=len(turns), decks=[
                    dict(characters=ch, cards=CARDS) for ch in CHARACTERS],
                trace=trace)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "generated")
    ap.add_argument("--verify", action="store_true", help="Rerun each seed and verify full trace equality.")
    args = ap.parse_args()
    if version("gitcg") != ENGINE:
        ap.error(f"install gitcg=={ENGINE}")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        result = run(seed)
        if args.verify:
            assert result == run(seed), f"seed {seed}: trace differs"
        (args.output / f"seed-{seed}.json").write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
        print(json.dumps({k: result[k] for k in ("engine", "rules", "seed", "winner", "rounds", "action_count")},
                         sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
