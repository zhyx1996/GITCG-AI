"""Collect one-step demonstrations from real Piovium games. Default is fully offline."""
import argparse
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from uuid import uuid4

from gitcg import ActionResponse, CreateParam, Game, GameStatus, low_level

from arena.pool import DeckPool
from baseline.baseline import Baseline, ENGINE, RULES, player_view, proto_dict
from bridge import require, response_for
from nextgen.features import WINDOW, memory_event, observe, hand_quotes, planning_info
from .client import Budget, Chat, parse_choice, request_body
from .flash import Meter, spent
from .view import VERSION, R6, compact, load_cards, messages, public_events
from .session import Session


def rule(actions):
    rank = {"use_skill": 0, "play_card": 1, "end_round": 2, "switch": 3, "tune": 4}
    def order(i):
        a = actions[i]
        f = a["features"]
        return rank[a["verb"]], -f["energy_cost"], -f["dice_cost"], i
    return min(range(len(actions)), key=order)


def eligible(actions, strategy):
    if len(actions) < 2:
        return False
    if strategy == "all":
        return True
    # Spend on genuine alternatives, ignoring lists inflated by tuning or end.
    alternatives = { (a["verb"], a.get("action_id"), a.get("target"), tuple(a.get("extra_targets", ())))
                    for a in actions if a["verb"] not in {"tune", "end_round"} }
    return len(alternatives) >= 2 and any(a["verb"] in {"use_skill", "play_card"} for a in actions)


def held_in(row, excluded):
    return (any(e.get("card_id") in excluded for e in row["entities"]) or
            any(int(a["action_id"].split("/")[-1]) in excluded
                for a in row["legal_actions"] if "action_id" in a))


class Run:
    def __init__(self, args, directory, send):
        self.args, self.directory, self.send = args, directory, send
        self.mode = args.mode
        self.cards = load_cards()
        self.sampler = random.Random(args.seed ^ 0x71C6)
        self.budget = Budget(args.max_calls, args.token_budget, args.output_tokens)
        self.events = []
        self.sessions = [Session(), Session()]
        self.audit = (directory/"actions.jsonl").open("x", encoding="utf8")

    def log(self, event):
        self.events.append(event)
        self.audit.write(compact(event)+"\n")
        self.audit.flush()

    def decide(self, row, events, flags, meta, enabled):
        actions = row["legal_actions"]
        default = rule(actions)
        if len(actions) == 1:
            return 0, "forced"
        if not enabled:
            return default, "rule"
        if not eligible(actions, self.args.strategy):
            return default, "filtered"
        if self.sampler.random() >= self.args.rate:
            return default, "sample_skip"
        prompt = messages(row, events, self.cards, flags, self.args.prompt_version)
        session = self.sessions[meta["seat"]] if self.args.prompt_version == R6 else None
        if session:
            prompt = session.prepare(prompt, meta)
        effort = self.args.reasoning_effort
        native_type = "disabled"
        if getattr(self.args, "native_thinking_plan_only", False):
            # r6 stores the whole-game strategy and current round plan in the
            # seat-local session. Thinking is enabled only while either plan is
            # still being established. Subsequent actions are concise calls.
            native_type = "enabled" if session and (
                "strategy" not in session.plans or "round_plan" not in session.plans
                or "action_sequence_plan" not in session.plans
            ) else "disabled"
        if effort == "adaptive":
            effort = "low" if "round_plan" in session.plans else "high"
        output_tokens = self.args.output_tokens
        if getattr(self.args, "native_thinking_plan_only", False) and native_type == "enabled":
            output_tokens = self.args.plan_output_tokens
        body = request_body(self.args.model, prompt, output_tokens,
                            self.args.no_thinking, effort,
                            getattr(self.args, "native_thinking", False)
                            or getattr(self.args, "native_thinking_plan_only", False),
                            native_type)
        if getattr(self.args, "native_thinking_plan_only", False):
            meta["requested_thinking"] = native_type
        if effort:
            meta["requested_effort"] = effort
        if self.mode == "mock":
            if not (self.directory/"example-request.json").exists():
                (self.directory/"example-request.json").write_text(
                    json.dumps(body, ensure_ascii=False, indent=2), encoding="utf8")
            meta.update(prompt_utf8=len(compact(prompt).encode()),
                        prompt_sha256=sha256(compact(body).encode()).hexdigest())
            if session:
                meta.update(strategy="模拟对局", round_plan="按基线行动", reason="离线验证")
                meta.update(session.accept(prompt, meta, default))
            return parse_choice(compact({"action": default}), len(actions)), "mock"
        def send_recorded(request):
            response = self.send(request)
            if isinstance(response, dict) and isinstance(response.get("model"), str):
                meta["response_model"] = response["model"][:128]
            choices = response.get("choices") if isinstance(response, dict) else None
            first = choices[0] if isinstance(choices, list) and choices else None
            msg = first.get("message") if isinstance(first, dict) else None
            fields = {k: msg[k] for k in ("reasoning_content", "reasoning")
                      if isinstance(msg, dict) and isinstance(msg.get(k), str) and msg[k].strip()}
            if fields:
                # Separate local provider output from training rows and review exports.
                key = {k: meta[k] for k in ("game", "seat", "step", "request")}
                with (self.directory / "provider-private.jsonl").open("a", encoding="utf8") as out:
                    out.write(compact(dict(key, fields=fields)) + "\n")
            return response

        def ask():
            return self.budget.ask(send_recorded, body, len(actions), meta,
                                   self.args.prompt_version in ("teacher-7.2-r5", R6),
                                   session.plans if session else None)
        index = ask()
        if self.args.retry and self.mode == "api":
            retries = []
            for _ in range(2):
                if index is not None or meta.get("error") not in {
                        "invalid_response", "HTTP_502", "HTTP_503", "HTTP_504", "timeout"}:
                    break
                import time
                retries.append({k:meta.pop(k) for k in ("request","usage","error","reserved","latency_ms") if k in meta})
                time.sleep(3)
                if meta.get("error") == "invalid_response" and native_type == "enabled":
                    body = request_body(self.args.model, prompt, self.args.output_tokens,
                                        True, None, False, "disabled")
                    meta["thinking_fallback"] = "disabled"
                    meta["requested_thinking"] = "disabled"
                self.budget.halted = ""
                index = ask()
            if retries:
                meta["retries"] = retries
            if index is None:
                self.budget.halted = self.budget.halted or "unresolved"
        if index is None:
            return default, "failed" if "error" in meta else "budget_skip"
        if session:
            meta.update(session.accept(prompt, meta, index))
        return index, "teacher"


class Seat(Baseline):
    def __init__(self, seat, errors, run, game_id, enabled, pending):
        super().__init__(seat, None, errors)
        self.run, self.game_id, self.enabled, self.pending = run, game_id, enabled, pending
        self.public = deque(maxlen=16)
        self.past = deque(maxlen=WINDOW)
        self.non_action = Counter()
        self.previous = None

    def record(self, kind, chosen, **data):
        # Non-action RPCs keep the baseline behavior. No raw payloads or labels.
        self.non_action[kind] += 1

    def on_notify(self, notification):
        try:
            self.latest = notification.state
            self.public.extend(public_events(notification, self.seat))
        except Exception as exc:
            self.errors.append((self.seat, type(exc).__name__))

    def on_action(self, req):
        try:
            return self.act(req)
        except Exception as exc:
            # Never throw into CFFI or include provider text/credentials in diagnostics.
            self.errors.append((self.seat, type(exc).__name__))
            return ActionResponse()

    def add_visible_fields(self, row, own):
        pass

    def act(self, req):
        moves = []
        previews = []
        for i, action in enumerate(req.action):
            if action.validity == 0:
                data = proto_dict(action)
                previews.append(data.pop("preview", []))
                moves.append(dict(engine_index=i, action=data))
        obs = player_view(self.latest, self.seat)
        row = observe(self.seat, obs, moves, self.past)
        if getattr(self.run, "public_step", False):
            from nextgen.preview import live_steps
            if len(previews) != len(row["legal_actions"]):
                raise ValueError("visible preview alignment")
            row["public_step"] = live_steps(previews, obs, self.seat)
        hand_quotes(req, obs["player"][self.seat], row["card_details"])
        from bridge import entities_for
        _, visible = entities_for(obs["player"][self.seat], obs["player"][1-self.seat])
        row["planning_targets"] = []
        row["planning"] = planning_info(req, obs["player"][self.seat], visible=visible,
                                        targets=row["planning_targets"])
        self.add_visible_fields(row, obs["player"][self.seat])
        if self.previous is not None:
            self.previous["next_public_count"] = obs["player"][1-self.seat]["hand_count"]
        if held_in(row, self.run.args.exclude):
            raise ValueError("held-out card in generated state")
        flags = {name: bool(obs["player"][seat].get("legend_used", False))
                 for name, seat in (("self", self.seat), ("opponent", 1-self.seat))}
        meta = dict(game=self.game_id, step=len(self.pending), seat=self.seat, round=obs["round_number"],
                    legal=len(moves), public_events=len(self.public))
        chosen, source = self.run.decide(row, self.public, flags, meta, self.enabled)
        reply = response_for(moves, chosen)
        if "payment31" in meta:
            from bridge import check_payment, costs
            raw = moves[chosen]["action"]
            paid = meta["payment31"]
            check_payment(costs(raw.get("required_cost", [])), paid,
                          obs["player"][self.seat].get("dice", []))
            tune = raw.get("elemental_tuning")
            if tune is not None and not tune.get("allow_tuning_any_dice"):
                require(len(paid)==1 and paid[0] not in (8,tune["target_dice"]), "invalid tuning")
            reply["used_dice"] = paid
        self.past.append(memory_event(row, chosen))
        meta.update(source=source, chosen=chosen, verb=row["legal_actions"][chosen]["verb"],
                    engine_index=reply["chosen_action_index"], used_dice=reply["used_dice"])
        self.run.log(meta)
        row.update(chosen=chosen, provenance=dict(meta, model=self.run.args.model, prompt_version=self.run.args.prompt_version,
                                                 public_history=list(self.public), legend_used=flags))
        self.pending.append(row)
        self.previous = row
        return ActionResponse(**reply)


def play(run, game_id, seed, decks, seats):
    errors, pending, players = [], [], []
    cp = CreateParam(*(DeckPool.to_deck(d) for d in decks), version=RULES)
    cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, seed)
    # Use independent deck shuffles by default. The seed alone is not a replay guarantee.
    game = Game(create_param=cp)
    for seat in (0, 1):
        player = Seat(seat, errors, run, game_id, seat in seats, pending)
        players.append(player)
        game.set_player(seat, player)
    info = dict(game=game_id, seed=seed, deck_ids=[d["id"] for d in decks], teacher_seats=seats)
    game.start()
    for _ in range(1024):
        if errors or not game.is_running():
            break
        game.step()
    info.update(status=game.status().name, actions=len(pending), io_errors=len(errors),
                non_action=dict(players[0].non_action + players[1].non_action))
    if errors or game.status() != GameStatus.FINISHED or not pending:
        return dict(info, status="rejected", rows=0)
    winner = game.winner()
    require(winner in (0, 1, None), "unexpected winner")
    expected = "mock" if run.mode == "mock" else "teacher"
    rows = []
    for row in pending:
        origin = row["provenance"]
        if origin["source"] == expected:
            row["outcome"] = .5 if winner is None else float(origin["seat"] == winner)
            row["imitation_weight"] = float(expected == "teacher")
            rows.append(row)
    if rows:
        final = run.directory/f"{expected}-{game_id}.jsonl"
        temp = final.with_suffix(".part")
        with temp.open("x", encoding="utf8") as stream:
            for row in rows:
                stream.write(compact(row)+"\n")
        temp.replace(final)
    return dict(info, winner=winner, rounds=game.round_number(), rows=len(rows))


def collect(args):
    require(low_level.version() == ENGINE, "wrong gitcg version")
    source = DeckPool(exclude=args.exclude, latest_only=args.version)
    client = Chat(args.endpoint, args.route, args.timeout) if args.mode == "api" else None
    rng = random.Random(args.seed)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]
    directory = args.out / (args.mode+"-"+prefix)
    directory.mkdir(exist_ok=False, parents=True)
    run = Run(args, directory, client)
    metered = bool(client and args.reference_budget)
    if metered:
        run.send = Meter(client, limit=args.reference_budget*10_000_000)
    report = dict(mode=args.mode, run=prefix, rules=RULES, gitcg=ENGINE, prompt_version=args.prompt_version,
                  model=args.model, strategy=args.strategy, exclude=sorted(args.exclude), games=[],
                  rate=args.rate, side=args.side, requested_games=args.games, version=args.version,
                  redraw_decks=args.redraw_decks,
                  no_thinking=args.no_thinking, reasoning_effort=args.reasoning_effort,
                  native_thinking=args.native_thinking,
                  native_thinking_plan_only=args.native_thinking_plan_only,
                  plan_output_tokens=args.plan_output_tokens)
    try:
        for n in range(args.games):
            if args.redraw_decks or n % 2 == 0:
                pair = source.pair(rng)
            decks = pair if args.redraw_decks or n % 2 == 0 else pair[::-1]
            seats = [0, 1] if args.side == "both" else [n % 2 if args.side == "alternate" else int(args.side)]
            game_seed = args.seed+n if args.redraw_decks else args.seed+n//2
            info = play(run, f"{prefix}-{n:04d}", game_seed, decks, seats)
            report["games"].append(info)
            print(compact(info), flush=True)
            if info["status"] == "rejected" or run.budget.halted or (
                    client and run.budget.calls >= run.budget.max_calls):
                break
    finally:
        run.audit.close()
        if metered:
            report["flash_cumulative_usd_upper_estimate"] = spent()/10_000_000
        if client:
            client.close()
        sizes = sorted(e["prompt_utf8"] for e in run.events if "prompt_utf8" in e)
        report.update(budget=asdict(run.budget), sources=Counter(e["source"] for e in run.events),
                      eligible=len(sizes), max_prompt_utf8=max(sizes, default=0),
                      total_prompt_utf8=sum(sizes), median_prompt_utf8=sizes[len(sizes)//2] if sizes else 0,
                      teacher_rows=sum(g["rows"] for g in report["games"]) if client else 0)
        (directory/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        print(directory)
    return directory, report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["mock", "api"], default="mock")
    p.add_argument("--out", type=Path, default=Path("runs/teacher"))
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--side", choices=["0", "1", "alternate", "both"], default="alternate")
    p.add_argument("--redraw-decks", action="store_true",
                   help="draw a new deck pair for every game instead of reusing it for a seat swap")
    p.add_argument("--strategy", choices=["all", "selective"], default="selective")
    p.add_argument("--rate", type=float, default=1., help="fraction sampled after strategy filtering")
    p.add_argument("--version", help="latest recorded tournament version, e.g. 6.3")
    p.add_argument("--exclude", type=int, nargs="+", default=[332004])
    p.add_argument("--endpoint", help="full chat completions endpoint, no credentials")
    p.add_argument("--model")
    p.add_argument("--retry", action="store_true", help="Retry selected errors twice")
    p.add_argument("--reference-budget", type=int, choices=range(1,1001), metavar="USD", help="Optional cumulative estimate at reference rates")
    p.add_argument("--prompt-version", choices=[VERSION,"teacher-7.2-r4","teacher-7.2-r5",R6], default=VERSION)
    thinking = p.add_mutually_exclusive_group()
    thinking.add_argument("--no-thinking", action="store_true", help="Explicitly disable reasoning")
    thinking.add_argument("--native-thinking", action="store_true",
                          help="disable LongCat thinking with only thinking.type=disabled")
    thinking.add_argument("--native-thinking-plan-only", action="store_true",
                          help="enable native thinking for initial and new-round plans only")
    thinking.add_argument("--reasoning-effort", choices=["low", "high", "adaptive"])
    p.add_argument("--route", choices=["proxy", "direct"], default="proxy")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--token-budget", type=int, default=0)
    p.add_argument("--output-tokens", type=int)
    p.add_argument("--plan-output-tokens", type=int, default=65536,
                   help="max output for native-thinking plan calls")
    p.add_argument("--timeout", type=float, default=45.)
    a = p.parse_args(argv)
    if a.reasoning_effort == "adaptive" and a.prompt_version != R6:
        p.error("adaptive requires teacher-7.2-r6")
    if (a.prompt_version == R6 and not a.no_thinking and not a.native_thinking
            and not a.native_thinking_plan_only
            and not a.reasoning_effort):
        a.reasoning_effort = "adaptive"
    if a.output_tokens is None:
        a.output_tokens = 512 if a.prompt_version == R6 else 128
    if not (0 < a.rate <= 1 and 1 <= a.games <= 1000 and 0 < a.seed < 2**31-a.games
            and a.output_tokens > 0 and a.plan_output_tokens > 0
            and math.isfinite(a.timeout) and a.timeout > 0):
        p.error("invalid games, seed, output limit or timeout")
    if a.mode == "api":
        if not a.endpoint or not a.model or a.max_calls <= 0 or a.token_budget <= 0:
            p.error("api mode requires --endpoint --model --max-calls --token-budget")
    else:
        a.model = a.model or "offline-mock"
    return a


if __name__ == "__main__":
    directory, report = collect(arguments())
    if any(g["status"] != "FINISHED" for g in report["games"]) or (
            report["mode"] == "api" and (not report["teacher_rows"] or report["budget"]["failures"]
                                         or report["budget"]["halted"] == "usage_missing")):
        raise SystemExit(1)
