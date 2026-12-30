from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import tempfile
from threading import Thread
import unittest
from pathlib import Path

import numpy as np

from .assemble import ffconcat_path, mix_music, seamless_loop, timestamp, validate
from .duel import deck_prompt, parser as duel_parser, run_duel
from .narration import clip_name


class FilmTest(unittest.TestCase):
    def test_plan_is_a_snapshot_for_each_action(self):
        from unittest.mock import patch
        from .prepare import build
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chapters = [dict(end=i, seat=0, round=i) for i in (1, 2)]
            (folder / "spectator-private.json").write_text(json.dumps(dict(chapters=chapters)))
            (folder / "actions.jsonl").write_text("\n".join(
                json.dumps(dict(seat=0, round=i, round_plan=f"plan {i}")) for i in (1, 2)))
            with patch("film.prepare.spectator_timeline", return_value=dict(chapters=chapters)):
                result = build(folder, folder, names=["A", "B"], models=["a", "b"],
                               exclude_last_chapter=False)
            self.assertEqual([c["plans"]["round_plan"] for c in result["chapters"]],
                             ["plan 1", "plan 2"])

    def test_clip_names_are_stable_and_distinguish_seats(self):
        self.assertEqual(clip_name(0, "测试"), clip_name(0, "测试"))
        self.assertNotEqual(clip_name(0, "测试"), clip_name(1, "测试"))

    def test_timestamp_and_concat_quote(self):
        self.assertEqual(timestamp(3_723_004), "01:02:03,004")
        self.assertIn("'\\''", ffconcat_path(Path("a'b.jpg")))

    def test_music_is_leveled_and_ducks_under_narration(self):
        rate = 48000
        length = rate * 6
        quiet = np.sin(np.arange(length) * 2 * np.pi * 220 / rate) * 0.08
        loud = np.sin(np.arange(length) * 2 * np.pi * 440 / rate) * 0.32
        bed = np.column_stack([quiet, quiet])
        bed[length // 2:] = np.column_stack([loud, loud])[length // 2:]
        voice = np.zeros((length, 2), dtype=np.float32)
        voice[rate * 3:rate * 4] = 0.3

        mixed = mix_music(voice, bed, rate)
        bed_only = mix_music(np.zeros_like(voice), bed, rate)
        rms = lambda values: np.sqrt(np.mean(values ** 2))
        # Measure two source passages whose original levels differ by 12 dB.
        self.assertAlmostEqual(
            20 * np.log10(rms(bed_only[rate:rate * 2])),
            20 * np.log10(rms(bed_only[rate * 4:rate * 5])),
            delta=1.0,
        )
        # Narration itself is untouched.
        voice_only = mix_music(voice, np.zeros_like(bed), rate)
        np.testing.assert_allclose(voice_only, voice)
        # Away from the fade-in/fade-out, the music is lowered while speaking.
        with_voice = mixed[rate * 3 + rate // 2:rate * 4] - voice[rate * 3 + rate // 2:rate * 4]
        without_voice = bed_only[rate * 3 + rate // 2:rate * 4]
        attenuation_db = 20 * np.log10(rms(with_voice) / rms(without_voice))
        self.assertLess(attenuation_db, -4.5)
        self.assertGreater(attenuation_db, -7.5)

    def test_looping_trims_silence_and_has_no_dropout_at_the_seam(self):
        rate = 48000
        t = np.arange(rate * 5) / rate
        envelope = np.ones_like(t)
        envelope[:rate // 2] = 0.0
        envelope[-rate // 2:] = 0.0
        # Smooth the transitions so the synthetic track resembles a fade.
        envelope = np.convolve(envelope, np.ones(rate // 20) / (rate // 20), mode="same")
        track = (np.sin(2 * np.pi * 330 * t) * 0.25 * envelope).astype(np.float32)
        loop = seamless_loop(np.column_stack([track, track]), rate)
        self.assertLess(len(loop), len(track) - rate)
        rms = lambda values: np.sqrt(np.mean(values ** 2))
        # The start of the loop is now the seam, not silence or a fading tail.
        self.assertGreater(20 * np.log10(rms(loop[:rate // 2])), -27.0)
        seam = np.concatenate([loop[-rate // 50:], loop[:rate // 50]])
        self.assertGreater(20 * np.log10(rms(seam)), -27.0)
        # Two cycles join without a sudden jump.
        self.assertLess(abs(float(loop[-1, 0] - loop[0, 0])), 0.02)

    def test_excluded_deck_is_absent_from_prompt(self):
        pool = {"a": {"characters": [], "cards": []}, "b": {"characters": [], "cards": []}}
        prompt = deck_prompt(pool, {"a"})
        self.assertIn('"b"', prompt)
        self.assertNotIn('"a":', prompt)

    def test_validation_pairs_tracks_with_cues(self):
        timeline = {
            "chapters": [
                {"seat": 0, "step": 3, "reason": "打出一张牌"},
            ],
            "players": [{"name": "甲"}, {"name": "乙"}],
        }
        record = {
            "cues": [{
                "seat": 0, "step": 3, "reason": "打出一张牌",
                "start": 100, "end": 900,
            }],
            "tracks": [{
                "seat": 0, "step": 3, "text": "打出一张牌", "at": 110,
                "duration": 0.2,
            }],
        }
        validate(record, timeline)
        record["tracks"][0]["at"] = 950
        with self.assertRaises(ValueError):
            validate(record, timeline)


class DuelTest(unittest.TestCase):
    def test_local_api_runs_a_complete_blind_selection_match(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if len(body["messages"]) == 1:
                    content = json.dumps(
                        {"deck": "raiden", "reason": "用熟悉阵容验证录制流程。"},
                        ensure_ascii=False,
                    )
                else:
                    state = json.loads(body["messages"][-1]["content"].splitlines()[0])
                    choices = next(
                        value for key, value in state.items() if key.startswith("候选[")
                    )
                    selected = next(
                        (item[0] for item in choices if item[1] == "use_skill"), 0
                    )
                    content = json.dumps(
                        {
                            "action": selected,
                            "reason": "按当前候选完成测试决策。",
                            "strategy": "保持阵容完整并测试所有流程。",
                            "round_plan": "逐项测试候选并完成本局。",
                        },
                        ensure_ascii=False,
                    )
                payload = {
                    "model": body["model"],
                    "choices": [{
                        "message": {"content": content},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                encoded = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        with tempfile.TemporaryDirectory() as temporary:
            with HTTPServer(("127.0.0.1", 0), Handler) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                args = duel_parser().parse_args([
                    "--output", temporary,
                    "--model-a", "local-stub",
                    "--model-b", "local-stub",
                    "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    "--seed", "103",
                    "--max-calls", "400",
                    "--token-budget", "1000000",
                ])
                try:
                    with redirect_stdout(io.StringIO()):
                        run_duel(args)
                finally:
                    server.shutdown()
                    thread.join()
            output = Path(temporary)
            picks = json.loads((output / "picks.json").read_bytes())
            self.assertEqual([pick["deck"] for pick in picks], ["raiden", "raiden"])
            self.assertEqual(len(list(output.glob("game*/actions.jsonl"))), 1)


if __name__ == "__main__":
    unittest.main()
