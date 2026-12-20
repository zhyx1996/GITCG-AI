"""Run two blind-selecting language models and save a spectator recording."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

from arena import match as arena
from agents.adapters import DECKS, desc
from teacher.client import Chat, parse_choice, request_body


DEFAULT_ENDPOINT = "http://127.0.0.1:3425/v1/chat/completions"


def deck_prompt(pool: dict[str, dict], excluded: set[str]) -> str:
    choices = {key: value for key, value in pool.items() if key not in excluded}
    if not choices:
        raise ValueError("all preset decks were excluded")
    return (
        "你参加七圣召唤 7.2 单局比赛。独立盲选最有把握赢的预组，双方互不知道对方选择，"
        "允许选择同一套。只输出 JSON："
        '{"deck":"预组英文键名","reason":"一句约 20 字的第一人称中文选牌目的"}。'
        "预组如下："
        + json.dumps(choices, ensure_ascii=False)
    )


class CachedChat(Chat):
    """Cache raw chat responses and retry malformed model decisions."""

    def __init__(self, endpoint: str, route: str, timeout: int, cache: Path):
        super().__init__(endpoint, route, timeout)
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def state(body: dict) -> dict | None:
        if len(body["messages"]) == 1:
            return None
        return json.loads(body["messages"][-1]["content"].splitlines()[0])

    @staticmethod
    def candidates(state: dict) -> list:
        return next(value for key, value in state.items() if key.startswith("候选["))

    def valid(self, body: dict, answer: dict) -> bool:
        try:
            if answer.get("model") != body["model"]:
                return False
            message = answer["choices"][0]["message"]["content"]
            if len(body["messages"]) == 1:
                choice = json.loads(message)
                pool = json.loads(
                    body["messages"][0]["content"].split("预组如下：", 1)[1]
                )
                return (
                    type(choice) is dict
                    and set(choice) == {"deck", "reason"}
                    and choice["deck"] in pool
                    and type(choice["reason"]) is str
                    and 0 < len(choice["reason"].strip()) <= 100
                )
            state = self.state(body)
            parse_choice(message, len(self.candidates(state)), {}, state["已有计划"])
            return True
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return False

    def __call__(self, body: dict) -> dict:
        body = json.loads(json.dumps(body, ensure_ascii=False))
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf8")
        ).hexdigest()
        destination = self.cache / (digest + ".json")
        if destination.exists():
            saved = json.loads(destination.read_bytes())
            if self.valid(body, saved):
                return saved

        state = self.state(body)
        if state is not None and "round_plan" not in state["已有计划"]:
            body["messages"][-1]["content"] += (
                "\n本回合首次决策，必须输出 round_plan。"
                "回答必须包含 action、reason、strategy、round_plan 四项。"
            )

        for attempt in range(3):
            try:
                answer = super().__call__(body)
                if self.valid(body, answer):
                    destination.write_bytes(
                        json.dumps(answer, ensure_ascii=False).encode("utf8")
                    )
                    return answer
                body["messages"][-1]["content"] += (
                    "\n必须返回正确的候选编号、动作理由和两项计划。只给要求的 JSON 对象。"
                )
            except Exception as error:
                if str(error) in {"HTTP_401", "HTTP_402", "HTTP_403", "HTTP_404", "HTTP_503"}:
                    raise ValueError("route unavailable") from error
            time.sleep(min(60, attempt * 8 + 5))
        raise ValueError("model returned no valid response after three attempts")


def deck_pool() -> dict[str, dict]:
    fields = ("characters", "cards")
    return {
        name: {
            zone: [desc(index).split()[0] for index in deck[zone]]
            for zone in fields
        }
        for name, deck in DECKS.items()
    }


def choose_deck(
    model: str,
    *,
    endpoint: str,
    route: str,
    timeout: int,
    output_tokens: int,
    reasoning_effort: str,
    cache: Path,
    prompt: str,
) -> dict:
    client = CachedChat(endpoint, route, timeout, cache)
    body = request_body(
        model,
        [{"role": "user", "content": prompt}],
        output_tokens,
        False,
        reasoning_effort,
    )
    for attempt in range(3):
        try:
            answer = client(body)
            return json.loads(answer["choices"][0]["message"]["content"])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(4)
    raise AssertionError("unreachable")


class SeatedMatch(arena.Match):
    def __init__(self, *args, models: tuple[str, str], **kwargs):
        super().__init__(*args, **kwargs)
        self.models = models

    def decide(self, row, events, flags, meta, enabled):
        self.args.model = self.models[meta["seat"]]
        if self.recorder:
            (self.directory / "progress.json").write_text(
                json.dumps(
                    {
                        "step": meta["step"],
                        "round": meta["round"],
                        "seat": meta["seat"],
                    }
                ),
                "utf8",
            )
        return super().decide(row, events, flags, meta, enabled)


def run_duel(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    pool = deck_pool()
    excluded = set(args.exclude_deck or ())
    unknown = excluded - pool.keys()
    if unknown:
        raise ValueError("unknown excluded decks: " + ", ".join(sorted(unknown)))
    models = (args.model_a, args.model_b)
    names = (args.name_a, args.name_b)

    selected = (args.deck_a, args.deck_b)
    if any(selected):
        if not all(selected):
            raise ValueError("--deck-a and --deck-b must be supplied together")
        picks = [
            {"seat": seat, "name": names[seat], "model": models[seat],
             "deck": selected[seat], "reason": "本局使用指定预组。"}
            for seat in range(2)
        ]
    else:
        prompt = deck_prompt(pool, excluded)
        chooser = lambda seat: choose_deck(
            models[seat],
            endpoint=args.endpoint,
            route=args.route,
            timeout=args.timeout,
            output_tokens=args.output_tokens,
            reasoning_effort=args.reasoning_effort,
            cache=cache,
            prompt=prompt,
        )
        with ThreadPoolExecutor(max_workers=2) as threads:
            picked = list(threads.map(chooser, range(2)))
        picks = [
            {"seat": seat, "name": names[seat], "model": models[seat], **picked[seat]}
            for seat in range(2)
        ]

    if set(pick["deck"] for pick in picks) & excluded:
        raise ValueError("a model selected an excluded deck")
    (output / "picks.json").write_text(
        json.dumps(picks, ensure_ascii=False, indent=2), "utf8"
    )

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 2**31)
    decks = []
    for seat, pick in enumerate(picks):
        deck = DECKS[pick["deck"]].copy()
        deck["cards"] = deck["cards"].copy()
        random.Random(seed + seat).shuffle(deck["cards"])
        decks.append(deck)

    original_chat, original_match = arena.Chat, arena.Match
    original_create = arena.CreateParam

    def make_chat(endpoint, route, timeout):
        return CachedChat(endpoint, route, timeout, cache)

    def make_match(*positional, **keywords):
        return SeatedMatch(*positional, models=models, **keywords)

    def fixed_create(*positional, **keywords):
        param = original_create(*positional, **keywords)
        param.set_attr(arena.low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0, 1)
        param.set_attr(arena.low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1, 1)
        return param

    options = [
        "--mode", "api",
        "--endpoint", args.endpoint,
        "--route", args.route,
        "--model", models[0],
        "--reasoning-effort", args.reasoning_effort,
        "--max-calls", str(args.max_calls),
        "--token-budget", str(args.token_budget),
        "--output-tokens", str(args.output_tokens),
        "--timeout", str(args.timeout),
    ]
    if args.retry:
        options.append("--retry")

    game = output / ("game" + str(time.time_ns()))
    try:
        arena.Chat, arena.Match, arena.CreateParam = make_chat, make_match, fixed_create
        # arena.match resolves Chat/Match when its Player objects are built.
        result = arena.match(["llm", "llm"], decks, seed, game, options)
    finally:
        arena.Chat, arena.Match, arena.CreateParam = original_chat, original_match, original_create
    saved = {"seed": seed, "models": models, "names": names, "game": game.name}
    (output / "duel.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2), "utf8"
    )
    print(game)
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--model-a", required=True)
    result.add_argument("--model-b", required=True)
    result.add_argument("--name-a", default="选手 A")
    result.add_argument("--name-b", default="选手 B")
    result.add_argument("--deck-a")
    result.add_argument("--deck-b")
    result.add_argument("--exclude-deck", action="append")
    result.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    result.add_argument("--route", choices=("direct", "proxy"), default="direct")
    result.add_argument("--reasoning-effort", choices=("low", "high"), default="high")
    result.add_argument("--output-tokens", type=int, default=16384)
    result.add_argument("--timeout", type=int, default=480)
    result.add_argument("--max-calls", type=int, default=170)
    result.add_argument("--token-budget", type=int, default=5_000_000)
    result.add_argument("--seed", type=int)
    result.add_argument("--retry", action=argparse.BooleanOptionalAction, default=True)
    return result


if __name__ == "__main__":
    run_duel(parser().parse_args())
