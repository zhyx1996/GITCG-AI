"""Recover missing player-view preparation rows from complete browser recordings.

Both seats replay their logged replies. The engine alone sees the starting pile
order. The caller receives samples only after the whole trajectory is verified.
"""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from gitcg import CreateParam, Deck, Game, GameStatus, low_level
from gitcg.proto.rpc_pb2 import Response
from google.protobuf.json_format import ParseDict

from baseline.baseline import Baseline, ENGINE, RULES
from bridge import require
from .match import Player
from .preparation import REPLY_FIELDS, human_choice, request_options


def _compare(saved, current, legacy_flags=False):
    for name in ("phase", "global", "entities", "legal_actions", "resources", "history",
                 "card_ledger", "own_modifiers", "decision_context", "state_costs",
                 "planning", "planning_targets", "card_details"):
        if name not in saved:
            continue
        value = current.get(name)
        if (name == "global" and "opp_ended_round" not in saved[name]
                and "decision_context" not in saved):
            value = {k: v for k, v in value.items() if k != "opp_ended_round"}
        if name == "card_details" and legacy_flags:
            # The old exporter predated both fields. It also omitted empty
            # modifier lists on cards that now have only an equipment/tag flag.
            value = {}
            for ref, detail in current[name].items():
                item = {k: v for k, v in detail.items() if k not in ("tags", "equipment")}
                if not item.get("mods") and not item.get("per_round") and not (
                        item.keys() - {"mods", "per_round", "quote"}):
                    item.pop("mods", None)
                    item.pop("per_round", None)
                if item:
                    value[ref] = item
        require(saved[name] == value, f"replay diverged in {name}")


class _ReplaySeat(Player):
    def _on_rpc(self, request):
        try:
            if self.errors:
                return Response()
            if self.seat == 0:
                self.run.serial += 1
            if request.HasField("action"):
                result = self.act(request.action)
                old = self.run.moves[len(self.pending)-1]["provenance"]
                require(old["engine_index"] == result.chosen_action_index and
                        old["used_dice"] == list(result.used_dice), "action reply mismatch")
                self.ledger.after_choice(self.pending[-1], self.pending[-1]["chosen"])
                return Response(action=result)
            if self.seat == 0:
                event = self.run.human.popleft()
                require(event["serial"] == self.run.serial, "human RPC out of order")
                raw = event["response"]["response"]
                reply = ParseDict({raw["$case"]: raw["value"]}, Response())
                row = human_choice(self, request, reply)
                row["provenance"]["serial"] = self.run.serial
                self.run.recovered.append(row)
                return reply
            if self.run.legacy_v2:
                # The V2 browser logged only special choices, using deterministic
                # opening defaults. Require a matching checkpoint and full trace.
                if request.HasField("reroll_dice"):
                    from agents.openshen import OpenShen
                    dice = OpenShen.reroll(self.latest.player[self.seat])
                    return Response(reroll_dice=dict(dice_to_reroll=dice))
                if request.HasField("choose_active"):
                    return Response(choose_active=Baseline.on_choose_active(self, request.choose_active))
                if request.HasField("switch_hands"):
                    return Response(switch_hands=Baseline.on_switch_hands(self, request.switch_hands))
            row, replies = request_options(self, request)
            saved = self.run.opponent.popleft()
            require(saved["provenance"]["before_step"] == len(self.pending), "opponent RPC out of order")
            _compare(saved, row, self.run.legacy_flags)
            i = saved["chosen"]
            require(type(i) is int and 0 <= i < len(replies), "invalid opponent choice")
            case = request.WhichOneof("request")
            return Response(**{case: {REPLY_FIELDS[case]: replies[i]}})
        except Exception as exc:
            # Never throw through the native callback, or replace a failed choice.
            self.errors.append(f"step {len(self.pending)} seat {self.seat}: {exc}")
            return Response()


def recover(folder, *, include_actions=False):
    folder = Path(folder)
    report = json.loads((folder/"report.json").read_bytes())
    require(report["rules"] == RULES == "v7.3.0" and low_level.version() == ENGINE,
            "engine mismatch")
    require(report["agents"] == ["human", "transformer"] and report["human_seat"] == 0
            and report["winner"] in (0, 1), "not a completed human game")
    orders = report.get("initial_order")
    require(orders and len(orders) == 2 and all(len(d) == 30 for d in orders), "missing pile order")
    moves = [json.loads(line) for line in (folder/"decisions.jsonl").read_bytes().splitlines()]
    require(len(moves) == report["steps"] and moves, "incomplete action trace")
    prep = [json.loads(line) for line in (folder/"preparation.jsonl").read_bytes().splitlines()]
    pending, errors = [], []
    legacy_flags = not any("tags" in d or "equipment" in d for r in moves + prep
                           for d in r.get("card_details", {}).values())
    legacy_v2 = not any(r["phase"] == "mulligan" for r in prep)
    if legacy_v2:
        checkpoint = Path("runs/v2-multi-01/last.pt")
        require(checkpoint.is_file() and sha256(checkpoint.read_bytes()).hexdigest()
                == report["checkpoint_sha256"], "missing opponent preparation log")

    def decide(row, events, flags, meta, enabled):
        saved = moves[len(pending)]
        old = saved["provenance"]
        require(all(old[k] == meta[k] for k in ("seat", "round", "step")), "action order mismatch")
        _compare(saved, row, legacy_flags)
        chosen = saved["chosen"]
        require(type(chosen) is int and 0 <= chosen < len(row["legal_actions"]), "invalid action index")
        meta["payment31"] = old["used_dice"]
        return chosen, "replay"

    run = SimpleNamespace(moves=moves, serial=0, human=deque(report["opening_and_choices"]),
                          legacy_flags=legacy_flags, legacy_v2=legacy_v2,
                          opponent=deque(r for r in prep if r["provenance"]["seat"] == 1),
                          starting_cards=[tuple(sorted(d)) for d in orders], recovered=[],
                          args=SimpleNamespace(exclude=[], model="replay", prompt_version=None),
                          boundaries=None, recorder=None, log=lambda _: None, decide=decide)
    own = moves[0]["provenance"]["seat"]
    decks = []
    for seat, pile in enumerate(orders):
        side = "self" if seat == own else "opponent"
        chars = [e["card_id"] for e in moves[0]["entities"]
                 if e["kind"] == "character" and e["side"] == side]
        require(len(chars) == 3, "missing starting characters")
        decks.append(Deck(chars, pile))
    cp = CreateParam(*decks, version=RULES)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0, 1)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1, 1)
    cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, report["seed"])
    game = Game(create_param=cp)
    players = [_ReplaySeat(i, errors, run, "replay", True, pending) for i in range(2)]
    for i, p in enumerate(players):
        game.set_player(i, p)
    game.start()
    for _ in range(1024):
        if errors or not game.is_running():
            break
        game.step()
    if errors:
        raise ValueError(str(errors[0]))
    require(game.status() == GameStatus.FINISHED and game.winner() == report["winner"]
            and game.round_number() == report["rounds"] and len(pending) == len(moves)
            and not run.opponent and not run.human, "incomplete replay or different result")
    # Audit the browser's own preparation samples as well, if present.
    direct = [r for r in prep if r["provenance"]["seat"] == 0]
    if direct:
        by_serial = {r["provenance"]["serial"]: r for r in run.recovered}
        require(len({r["provenance"]["serial"] for r in direct}) == len(direct),
                "duplicate human preparation event")
        for saved in direct:
            current = by_serial[saved["provenance"]["serial"]]
            _compare(saved, current)
            require(saved["chosen"] == current["chosen"] and
                    saved["provenance"] == current["provenance"], "different human preparation reply")
    if include_actions:
        return run.recovered, pending
    return run.recovered
