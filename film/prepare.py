"""Build the timeline and local replay page used by the video recorder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave
import torch

from arena.spectator import spectator_timeline
from .narration import clip_name
from nextgen.catalog import Catalog
from nextgen.features import batch
from nextgen.policy import Policy


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes() / stream.getframerate()


def build(
    run: Path,
    game: Path,
    *,
    names: list[str],
    models: list[str],
    exclude_last_chapter: bool = True,
    checkpoint: Path | None = None,
) -> dict:
    actions = [
        json.loads(line) for line in (game / "actions.jsonl").read_bytes().splitlines()
    ]
    values = {}
    if checkpoint:
        model = Policy().eval()
        model.restore(checkpoint)
        catalog = Catalog()
        rows, indexes = [], []
        decisions_path = game / "decisions.jsonl"
        decision_rows = [
            json.loads(line) for line in decisions_path.read_bytes().splitlines()
        ] if decisions_path.exists() else []
        for decision in decision_rows:
            provenance = decision.get("provenance", {})
            if provenance.get("seat") != 1:
                continue
            row = {key: value for key, value in decision.items()
                   if key not in ("provenance", "chosen", "outcome", "next_public_count")}
            rows.append(row)
            indexes.append(provenance.get("step"))
        if rows:
            with torch.inference_mode():
                _, logits, _ = model(**batch(rows, catalog))
            values.update(zip(indexes, logits.sigmoid().tolist(), strict=True))
    raw = json.loads((game / "spectator-private.json").read_bytes())
    timeline = spectator_timeline(raw)
    original = raw["chapters"]
    steps = {item["end"]: index for index, item in enumerate(original)}
    if len(steps) != len(original):
        raise ValueError("spectator chapters do not have unique event endpoints")

    previous: list[dict] = [{}, {}]
    rounds: list[int | None] = [None, None]
    for chapter in timeline["chapters"]:
        chapter["clips"] = []
        index = steps.get(chapter["end"])
        if index is None or (exclude_last_chapter and index == len(original) - 1):
            continue
        action = actions[index]
        seat = action["seat"]
        if (seat, action["round"]) != (chapter["seat"], chapter["round"]):
            raise ValueError("action and spectator chapter are out of sync")
        if rounds[seat] != action["round"]:
            previous[seat].pop("round_plan", None)
            rounds[seat] = action["round"]
        for field in ("strategy", "round_plan"):
            if field in action:
                previous[seat][field] = action[field]
        plan = action.get("plans", previous[seat])
        if plan != previous[seat]:
            previous[seat] = dict(plan)
        chapter.update(
            seat=seat,
            step=index,
            plans=dict(previous[seat]),
            reason=action.get("reason", ""),
        )
        if index in values:
            chapter["value_probability"] = values[index]
        audio = run / "audio" / clip_name(seat, chapter["reason"])
        if chapter["reason"] and audio.exists():
            chapter["clips"] = [{
                "seat": seat,
                "text": chapter["reason"],
                "file": audio.name,
                "duration": wav_duration(audio),
            }]

    players = [
        {
            "name": names[seat],
            "route": models[seat],
            "model": models[seat],
        }
        for seat in range(2)
    ]
    picks_path = run / "picks.json"
    intro = []
    if picks_path.exists():
        picks = json.loads(picks_path.read_bytes())
        for seat, pick in enumerate(picks[:2]):
            text = pick.get("reason", "")
            audio = run / "audio" / clip_name(seat, text)
            clip = {
                "seat": seat,
                "text": text,
                "file": audio.name,
                "duration": wav_duration(audio),
            } if text and audio.exists() else None
            intro.append(clip or {"seat": seat, "text": text})
            if text and len(timeline["chapters"]) > seat + 1:
                chapter = timeline["chapters"][seat + 1]
                chapter.update(
                    seat=seat,
                    step=f"pick-{seat}",
                    plans={},
                    reason=text,
                    clips=[clip] if clip else [],
                    intro=True,
                )

    timeline.update(players=players, intro=intro, sample=False)
    return timeline


def run(args: argparse.Namespace) -> None:
    run_dir = args.run.resolve()
    game = args.game.resolve() if args.game else max(
        path for path in run_dir.glob("game*") if path.is_dir()
    )
    picks_path = run_dir / "picks.json"
    picks = json.loads(picks_path.read_bytes()) if picks_path.exists() else [{}, {}]
    names = args.name or [
        picks[seat].get("name", f"选手 {'AB'[seat]}") for seat in range(2)
    ]
    models = args.model or [
        picks[seat].get("model", picks[seat].get("route", "unknown"))
        for seat in range(2)
    ]
    if len(names) != 2 or len(models) != 2:
        raise ValueError("exactly two names and two models are required")
    timeline = build(run_dir, game, names=names, models=models,
                     checkpoint=args.checkpoint)
    (run_dir / "timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False, separators=(",", ":")), "utf8"
    )
    (run_dir / "index.html").write_bytes(Path(__file__).with_name("render.html").read_bytes())
    from arena.studio import spectator_module

    ui = spectator_module()
    old, new = (
        b"spectatorMode:true, style:",
        b"spectatorMode:true, autoHeight:false, style:",
    )
    if ui.count(old) != 1:
        raise ValueError("Piovium web UI adapter does not match the pinned version")
    (run_dir / "ui.js").write_bytes(ui.replace(old, new))
    print(run_dir / "timeline.json")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--game", type=Path)
    result.add_argument("--name", action="append")
    result.add_argument("--model", action="append")
    result.add_argument("--checkpoint", type=Path)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
