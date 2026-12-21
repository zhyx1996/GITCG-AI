"""Create optional voice tracks with a local Drama3 Studio-compatible API."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

import requests


DEFAULT_ENDPOINT = "http://127.0.0.1:8879/api/"


def clip_name(seat: int, text: str) -> str:
    return f"{seat}-{sha256(text.encode('utf8')).hexdigest()[:12]}.wav"


def performance(seat: int, text: str) -> tuple[str, str]:
    if any(word in text for word in ("斩杀", "打穿", "收尾！", "兴奋")):
        tag = "[兴奋]"
    elif any(word in text for word in ("反打", "扛", "撑住", "保命", "背水", "拼")):
        tag = "[坚定]"
    elif any(word in text for word in ("别急", "省", "留着", "危险", "残血", "换下去")):
        tag = "[谨慎]"
    elif any(word in text for word in ("收掉", "带走", "击倒", "爆发", "直接")):
        tag = "[自信]"
    else:
        tag = "[专注]"
    direction = (
        "像在激烈对局中脱口而出的盘算，声音明亮有精神，节奏自然利落；"
        "说到击杀或连招时更有冲劲，提到保命和留资源时稍微收紧。"
        if seat == 0
        else
        "像沉着高手在胜负关键处低声推演，语气笃定而带锋芒；"
        "说到击杀或连招时更有力度，提到留资源或换人时更谨慎。"
    )
    return direction, tag + text


class Studio:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint.rstrip("/") + "/"
        self.session = requests.Session()
        self.session.trust_env = False

    def get(self, path: str):
        response = self.session.get(self.endpoint + path, timeout=30)
        response.raise_for_status()
        return response.json()

    def upload_reference(self, audio: Path, transcript: str) -> dict:
        with audio.open("rb") as stream:
            response = self.session.post(
                self.endpoint + "reference-audio",
                files={"audio": (audio.name, stream)},
                timeout=60,
            )
        response.raise_for_status()
        return {"id": response.json()["id"], "text": transcript, "speaker": 0}

    def render(
        self,
        *,
        output: Path,
        seat: int,
        text: str,
        direction: str,
        binding: dict,
        model: str,
    ) -> None:
        receipt = output.with_suffix(".json")
        if output.exists() and receipt.exists():
            return
        payload = {
            "mode": "tts",
            "text": text,
            "direction": direction,
            "model": model,
            "automatic_length": True,
            "silence_retry": True,
            "voice_bindings": [binding],
        }
        response = self.session.post(self.endpoint + "jobs", json=payload, timeout=60)
        if not response.ok:
            raise RuntimeError(f"TTS request failed: HTTP {response.status_code}")
        job = response.json()["id"]
        while True:
            result = self.get("jobs/" + job)
            if result.get("status") == "complete":
                source = result.get("output") or result["result"]["output"]
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(Path(source).read_bytes())
                receipt.write_text(
                    json.dumps(
                        {"text": text, "seat": seat, "direction": direction},
                        ensure_ascii=False,
                    ),
                    "utf8",
                )
                return
            if result.get("status") not in {"queued", "running"}:
                raise RuntimeError(f"TTS job failed: {result.get('error', 'unknown error')}")
            time.sleep(2)


def tasks(run: Path, seats: set[int]) -> list[tuple[int, str]]:
    picks_path = run / "picks.json"
    result = []
    if picks_path.exists():
        for seat, pick in enumerate(json.loads(picks_path.read_bytes())):
            if pick.get("reason") and seat in seats:
                result.append((seat, pick["reason"]))
    games = sorted(path for path in run.glob("game*") if path.is_dir())
    if not games:
        raise FileNotFoundError("no game directory below " + str(run))
    game = games[-1]
    for line in (game / "actions.jsonl").read_bytes().splitlines():
        action = json.loads(line)
        if action.get("reason") and action["seat"] in seats:
            result.append((action["seat"], action["reason"]))
    return result


def make_bindings(studio: Studio, args: argparse.Namespace) -> list[dict]:
    names = (args.speaker_a, args.speaker_b)
    references = (args.reference_a, args.reference_b)
    transcripts = (args.transcript_a, args.transcript_b)
    catalog = None
    result = []
    selected = set(args.seat)
    for seat in range(2):
        if seat not in selected:
            result.append(None)
            continue
        if references[seat]:
            if not transcripts[seat]:
                raise ValueError(f"--transcript-{('a','b')[seat]} is required with a reference")
            result.append(studio.upload_reference(references[seat], transcripts[seat]))
            continue
        if catalog is None:
            catalog = {item["name"]: item["id"] for item in studio.get("voices")["voices"]}
        if names[seat] not in catalog:
            raise ValueError(f"TTS voice not found: {names[seat]}")
        result.append({"voice_id": catalog[names[seat]], "speaker": 0})
    return result


def run(args: argparse.Namespace) -> None:
    studio = Studio(args.endpoint)
    model = studio.get("model")["selected_directory"]
    bindings = make_bindings(studio, args)
    work = tasks(args.run, set(args.seat))
    audio = args.run / "audio"
    audio.mkdir(exist_ok=True)

    def render(item: tuple[int, str]):
        seat, original = item
        direction, spoken = performance(seat, original)
        output = audio / clip_name(seat, original)
        studio.render(
            output=output,
            seat=seat,
            text=spoken,
            direction=direction,
            binding=bindings[seat],
            model=model,
        )
        return seat, original

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(render, item) for item in work]
        for number, future in enumerate(as_completed(futures), 1):
            seat, text = future.result()
            print(f"{number}/{len(work)} seat={seat} {text}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    result.add_argument("--speaker-a", default="爱农中文")
    result.add_argument("--speaker-b", default="搜幽灵中文")
    result.add_argument("--reference-a", type=Path)
    result.add_argument("--reference-b", type=Path)
    result.add_argument("--transcript-a")
    result.add_argument("--transcript-b")
    result.add_argument("--workers", type=int, default=3)
    result.add_argument("--seat", type=int, action="append", choices=(0, 1),
                        help="only synthesize selected seat, repeatable")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
