"""Encode a screencast, narration tracks, and optional background music."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np


MUSIC_LEVEL_DB = -22.0
MUSIC_DUCK_DB = 6.0


def timestamp(milliseconds: int) -> str:
    seconds, rest = divmod(milliseconds, 1000)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{second:02},{rest:03}"


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth a control curve while keeping its original length."""
    if window <= 1:
        return values
    weights = np.hanning(window)
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, weights / weights.sum(), mode="valid")


def _per_hop_energy(samples: np.ndarray, hop: int) -> np.ndarray:
    power = np.mean(samples.astype(np.float64) ** 2, axis=1)
    return np.array([
        np.mean(power[offset:offset + hop])
        for offset in range(0, len(power), hop)
    ])


def seamless_loop(music: np.ndarray, rate: int) -> np.ndarray:
    """Trim silent tails and overlap the remaining ends into a gapless loop."""
    if music.ndim != 2 or not len(music):
        raise ValueError("invalid music track")
    hop = max(1, rate // 50)
    power = _per_hop_energy(music, hop)
    if not np.isfinite(power).all() or np.max(power) <= 1e-12:
        raise ValueError("silent music track")
    envelope_db = 10 * np.log10(np.maximum(power, 1e-12))
    # Ignore quiet lead-in and fade-out that would otherwise become an
    # audible hole every time the track repeats. The threshold follows the
    # track's own level so quieter ambient tracks work as well as loud ones.
    gate_db = max(float(np.percentile(envelope_db, 90)) - 32.0, -72.0)
    active = np.flatnonzero(envelope_db >= gate_db)
    start = max(0, int(active[0]) * hop - hop)
    end = min(len(music), (int(active[-1]) + 1) * hop + hop)
    segment = music[start:end]
    length = len(segment)
    fade = min(round(rate * 1.0), length // 4)
    if fade < 2:
        return segment.copy()
    loop_length = length - fade
    periodic = segment[:loop_length].copy()
    # Equal-power overlap: the outgoing tail at the end of the source and
    # the incoming head at the start cross over at the loop seam.
    theta = (np.arange(fade, dtype=np.float32) + 0.5) * (np.pi / 2) / fade
    periodic[:fade] = (
        segment[:fade] * np.sin(theta)[:, None]
        + segment[loop_length:] * np.cos(theta)[:, None]
    )
    return periodic


def mix_music(
    voice: np.ndarray,
    bed: np.ndarray,
    rate: int,
    level_db: float = MUSIC_LEVEL_DB,
    duck_db: float = MUSIC_DUCK_DB,
) -> np.ndarray:
    """Level the music to a consistent loudness and duck it under narration.

    A single gain applied to a mastered track leaves quiet passages far below
    speech and loud passages loud enough to mask it. Normalize with a slowly
    varying gain instead, then lower the music while the narrator is speaking.
    """
    if voice.shape != bed.shape or voice.ndim != 2:
        raise ValueError("narration and music must have the same stereo shape")
    if not np.isfinite(voice).all() or not np.isfinite(bed).all():
        raise ValueError("audio contains non-finite samples")
    if not len(voice):
        return voice.copy()

    hop = max(1, rate // 25)
    count = (len(voice) + hop - 1) // hop
    sample_centers = (np.arange(count) + 0.5) * hop

    # A 40 ms RMS measurement followed by a 1.2 s Hann window gives a smooth
    # loudness envelope without flattening the phrasing of the music.
    music_power = _per_hop_energy(bed, hop)
    music_db = 10 * np.log10(np.maximum(music_power, 1e-12))
    gain_db = _smooth(np.clip(level_db - music_db, -12.0, 12.0), 31)
    gain = 10 ** (np.interp(np.arange(len(bed)), sample_centers, gain_db) / 20)
    music = bed * gain[:, None]

    # Estimate speech activity from the narration alone. The one second
    # smoothing opens the duck before a phrase and releases it gradually.
    voice_db = 10 * np.log10(np.maximum(_per_hop_energy(voice, hop), 1e-12))
    activity = _smooth(np.clip((voice_db + 48.0) / 24.0, 0.0, 1.0), 25)
    duck = 10 ** (-duck_db * np.interp(
        np.arange(len(voice)), sample_centers, activity
    ) / 20)
    return (voice + music * duck[:, None]).astype(np.float32)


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
        loops = []
        for item in args.music:
            decoded = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(item),
                "-ac", "2", "-ar", str(rate), "-f", "f32le", "-",
            ])
            music = np.frombuffer(decoded, np.float32).reshape(-1, 2)
            if not np.isfinite(music).all() or not len(music):
                raise ValueError(f"invalid music track: {item}")
            loops.append(seamless_loop(music, rate))
        while cursor < len(bed):
            for music in loops:
                count = min(len(music), len(bed) - cursor)
                bed[cursor:cursor + count] += music[:count]
                cursor += count
                if cursor == len(bed):
                    break
        audio = mix_music(
            audio, bed, rate,
            level_db=args.music_level, duck_db=args.music_duck,
        )
        edge_in = min(round(rate * 0.15), len(audio))
        audible_end = min(round(length * rate), len(audio))
        edge_out = min(round(rate * 0.5), audible_end)
        audio[:edge_in] *= np.linspace(0.0, 1.0, edge_in, dtype=np.float32)[:, None]
        audio[audible_end - edge_out:audible_end] *= np.linspace(
            1.0, 0.0, edge_out, dtype=np.float32
        )[:, None]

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
    result.add_argument(
        "--music-level", type=float, default=MUSIC_LEVEL_DB,
        help="target RMS of the music bed in dBFS while nobody is speaking",
    )
    result.add_argument(
        "--music-duck", type=float, default=MUSIC_DUCK_DB,
        help="extra attenuation of the music under narration in dB",
    )
    result.add_argument("--crf", type=int, default=16)
    result.add_argument("--preset", default="veryfast")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
