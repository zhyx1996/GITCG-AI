"""Run a DeepSeek API versus local Transformer film match."""
import argparse
import json
from pathlib import Path
import random

from agents.adapters import DECKS
from arena import match as arena


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:3425/v1/chat/completions")
    parser.add_argument("--model", default="deepseek/deepseek-flash")
    parser.add_argument("--deck-a", default="moonbloom", choices=sorted(DECKS))
    parser.add_argument("--deck-b", default="raiden", choices=sorted(DECKS))
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--reasoning-effort", choices=("low", "high"), default="high")
    parser.add_argument("--output-tokens", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-calls", type=int, default=180)
    parser.add_argument("--token-budget", type=int, default=4_000_000)
    parser.add_argument("--retry", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    picks = [
        {"seat": 0, "name": "DeepSeek", "model": args.model,
         "deck": args.deck_a, "reason": "使用月绽放体系，依靠持续反应和召唤压制。"},
        {"seat": 1, "name": "Transformer", "model": "local/gpu500",
         "deck": args.deck_b, "reason": "使用雷元素体系，测试模仿学习权重的实战决策。"},
    ]
    (args.output / "picks.json").write_text(
        json.dumps(picks, ensure_ascii=False, indent=2), "utf8"
    )
    decks = [DECKS[args.deck_a].copy(), DECKS[args.deck_b].copy()]
    for index, deck in enumerate(decks):
        deck["cards"] = deck["cards"].copy()
        random.Random(args.seed + index).shuffle(deck["cards"])
    api = [
        "--mode", "api", "--endpoint", args.endpoint, "--route", "direct",
        "--model", args.model, "--reasoning-effort", args.reasoning_effort,
        "--max-calls", str(args.max_calls), "--token-budget", str(args.token_budget),
        "--output-tokens", str(args.output_tokens), "--timeout", str(args.timeout),
    ]
    if args.retry:
        api.append("--retry")
    game = args.output / "game"
    result = arena.match(
        ["llm", "transformer"], decks, args.seed, game, api,
        checkpoint=args.checkpoint, headless=False,
    )
    (args.output / "duel.json").write_text(json.dumps(
        {"seed": args.seed, "models": [args.model, "local/gpu500"],
         "names": ["DeepSeek", "Transformer"], "game": game.name,
         "result": result},
        ensure_ascii=False, indent=2,
    ), "utf8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
