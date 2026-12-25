"""Convert GGScanner GCG JSON messages into the live model input stream.

The GGScanner capture process writes one decoded GCG message per JSONL line.
This bridge validates the capture format, projects each message through the
player-visible input layer, and appends both records atomically enough for a
long-running reader to follow the files.

Usage:
    python -m arena.gcg_live snapshots.jsonl context.jsonl visible.jsonl

``snapshots.jsonl`` may contain object-wrapped ``GCGAskDuelRsp`` messages.
The bridge also accepts already valid ``gcg-raw-v1`` lines.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import TextIO

from .protocol_input import context, model_input


def _uint(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("expected uint32")
    return value


def _duel(record: dict) -> dict:
    if record.get("schema") == "gcg-raw-v1":
        return record
    if record.get("retcode", 0) != 0:
        raise ValueError("failed GCG response")
    duel = record.get("duel")
    if not isinstance(duel, dict):
        raise ValueError("missing GCG duel")
    viewer = _uint(duel.get("controller_id"))
    fields = duel.get("field_list")
    if viewer not in (1, 2) or not isinstance(fields, list) or len(fields) != 2:
        raise ValueError("ambiguous viewer")
    seats = {_uint(field.get("controller_id")) for field in fields}
    if seats != {1, 2} or duel.get("round") is None:
        raise ValueError("incomplete duel snapshot")
    seen: set[int] = set()
    for card in duel.get("card_list", []):
        guid = _uint(card.get("guid"))
        if not guid or guid in seen:
            raise ValueError("ambiguous card reference")
        seen.add(guid)
    return {"schema": "gcg-raw-v1", "viewer": viewer, "duel": duel}


def convert(record: dict) -> tuple[dict, dict, dict]:
    raw = _duel(record)
    visible_context = context(raw)
    visible = model_input(visible_context)
    return raw, visible_context, visible


def _append(stream: TextIO, value: dict) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()


def _source_exists(source: Path) -> bool:
    """Windows may reject stat/delete calls while a writer briefly holds the file."""
    try:
        return source.exists()
    except OSError:
        return True


def run(
    source: Path,
    context_path: Path,
    visible_path: Path,
    poll: float = 0.25,
    stop: threading.Event | None = None,
) -> None:
    context_path.parent.mkdir(parents=True, exist_ok=True)
    visible_path.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with (
        source.open("r", encoding="utf-8-sig") as incoming,
        context_path.open("a", encoding="utf-8") as context_output,
        visible_path.open("a", encoding="utf-8") as visible_output,
    ):
        while stop is None or not stop.is_set():
            line = incoming.readline()
            if not line:
                if stop is not None and stop.is_set():
                    return
                if stop is None and not _source_exists(source):
                    return
                time.sleep(poll)
                continue
            offset += len(line.encode("utf-8"))
            if not line.strip():
                continue
            try:
                raw, visible_context, visible = convert(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid GCG snapshot at byte {offset}: {error}") from None
            _append(context_output, {"raw": raw, "context": visible_context})
            _append(visible_output, visible)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("context", type=Path)
    parser.add_argument("visible", type=Path)
    parser.add_argument("--poll", type=float, default=0.25)
    args = parser.parse_args()
    run(args.snapshots, args.context, args.visible, args.poll)


if __name__ == "__main__":
    main()
