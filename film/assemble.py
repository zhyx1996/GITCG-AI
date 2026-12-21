"""Encode a screencast, narration tracks, and optional background music."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np


def timestamp(milliseconds: int) -> str:
    seconds, rest = divmod(milliseconds, 1000)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02},{rest:03}"


def ffconcat_path(path: Path, base: Path | None = None) -> str:
    selected = path.resolve()
    if base is not None:
        selected = Path(os.path.relpath(selected, base.resolve()))
    normalized = selected.as_posix().replace("'", "'\\''")
    return f"file '{normalized}'"


def validate(record: dict, timeline: dict) -> None:
    reasons = [chapter for chapter in timeline["chapters"] if chapter.get("reason")]
    actual = [(cue["step"], cue["seat"], cue["reason"]) for cue in record["cues"]]
    expected = [(chapter.get("step"), chapter["seat"], chapter["reason"]) for chapter in reasons]
    if actual != expected:
        raise ValueError("captions do not match timeline")
    for track in record["tracks"]:
        match = next(
            (
                cue
                for cue in record["cues"]
                if (cue["step"], cue["seat"], cue["reason"])
                == (track.get("step"), track["seat"], track["text"])
            ),
            None,
        )
        if match is None:
            raise ValueError("narration track does not match a timeline caption")
        if not (
            match["start"] <= track["at"]
            and track["at"] + track["duration"] * 1000 <= match["end"]
        ):
            raise ValueError("narration falls outside its timeline cue")


def run(args: argparse.Namespace) -> None:
    directory = args.run.resolve()
    record = json.loads((directory / f"{args.name}.json").read_bytes())
    timeline = json.loads((directory / "timeline.json").read_bytes())
    validate(record, timeline)
    begin = record["begin"]
    length = (record["finish"] - begin) / 1000
    times = np.maximum.accumulate(
        [max(0, round(item - begin)) for item in record["times"]]
    )
    times[0] = 0
    lines = ["ffconcat version 1.0"]
    for index, instant in enumerate(times):
        until = times[index + 1] if index + 1 < len(times) else round(length * 1000)
        if until <= instant:
            continue
        lines.extend([
            ffconcat_path(
                directory / f"{args.name}-frames" / f"{index}.jpg", directory
            ),
            "option framerate 1000",
            f"duration {(until - instant) / 1000:.3f}",
        ])
    lines.extend([
        ffconcat_path(
            directory / f"{args.name}-frames" / f"{len(times) - 1}.jpg", directory
        ),
        "option framerate 1000",
    ])
    video_list = directory / f"{args.name}.ffconcat"
    video_list.write_text("\n".join(lines) + "\n", "utf8")

    rate = 48000
    audio = np.zeros((int(rate * length) + rate, 2), dtype=np.float32)
    for clip in record["tracks"]:
        source = directory / "audio" / clip["file"]
        decoded = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(source),
            "-ac", "1", "-ar", str(rate), "-f", "f32le", "-",
        ])
        samples = np.frombuffer(decoded, np.float32)
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) <= 0.002:
            raise ValueError(f"silent or invalid narration: {source}")
        samples = samples * min(
            0.78 / np.max(np.abs(samples)),
            0.111 / np.sqrt(np.mean(samples ** 2)),
        )
        offset = round(max(0, (clip["at"] - begin) / 1000) * rate)
        end = offset + len(samples)
        if end > len(audio):
            raise ValueError("narration extends past the recording")
        pan = np.array([1.0, 0.92] if clip["seat"] == 0 else [0.92, 1.0])
        audio[offset:end] += samples[:, None] * pan

    if args.music:
        bed = np.zeros_like(audio)
        cursor = 0
        while cursor < len(bed):
            for item in args.music:
                decoded = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-i", str(item),
                    "-ac", "2", "-ar", str(rate), "-f", "f32le", "-",
                ])
                music = np.frombuffer(decoded, np.float32).reshape(-1, 2)
                if not np.isfinite(music).all() or not len(music):
                    raise ValueError(f"invalid music track: {item}")
                count = min(len(music), len(bed) - cursor)
                bed[cursor:cursor + count] += music[:count]
                cursor += count
                if cursor == len(bed):
                    break
        edge = min(rate * 2, len(bed))
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        bed[:edge] *= ramp[:, None]
        bed[-edge:] *= ramp[::-1, None]
        audio += bed * args.music_volume

    narration = directory / f"{args.name}.wav"
    with wave.open(str(narration), "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(audio, -0.96, 0.96) * 32767).astype("<i2").tobytes())

    subtitles = []
    for number, cue in enumerate(record["cues"], 1):
        if cue["end"] <= cue["start"]:
            continue
        seat = cue["seat"]
        subtitles.append(
            f"{number}\n{timestamp(round(cue['start'] - begin))} --> "
            f"{timestamp(round(cue['end'] - begin))}\n"
            f"{timeline['players'][seat]['name']}　{cue['reason']}\n"
        )
    (directory / f"{args.name}.srt").write_text("\n".join(subtitles), "utf-8-sig")

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(video_list),
        "-i", str(narration),
        "-vf", "fps=30,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
    ]
    output = directory / f"{args.name}.mp4"
    command.extend([
        "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
        "-movflags", "+faststart", "-t", f"{length:.3f}", str(output),
    ])
    subprocess.run(command, cwd=directory, check=True)
    print(output)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--name", default="review")
    result.add_argument("--music", type=Path, action="append")
    result.add_argument("--music-volume", type=float, default=0.12)
    result.add_argument("--crf", type=int, default=16)
    result.add_argument("--preset", default="veryfast")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
