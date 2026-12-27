"""One CPU optimizer step, in-memory round trip, and whole-game holdout checks."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
from importlib.metadata import version

import torch
from bridge import export, require, response_for
from .policy import Config, EntityPolicy, OriginalPolicy, SCHEMA_VERSION, collect_vocab, collate
from .train import loss_for, load_model, read_rows

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "baseline" / "generated"
OUTPUT = ROOT / "runs" / "smoke"
HASHES = {
    1729: "39a0d15dfad661f3782ec35b748ecceb24a8e56517e1c2637d56d1ea33bb9207",
    1730: "80c3a5659063a632b578d2f23cd954765696c1678b12559348d176556084fa51",
}


def prepare(seed, replay):
    src = SOURCE / f"seed-{seed}.json"
    raw = src.read_bytes()
    require(sha256(raw).hexdigest() == HASHES[seed], "fixture differs from original zip")
    game = json.loads(raw)
    if replay:
        from baseline.baseline import run
        for _ in range(2):
            actual = run(seed)
            require(actual == dict(game, package=version("gitcg"), engine=version("gitcg")), "Piovium trace mismatch")
    dst = OUTPUT / f"seed-{seed}.jsonl"
    export(src, dst)
    samples = read_rows(dst)
    steps = [s for s in game["trace"] if s["kind"] == "action"]
    require(len(samples) == len(steps), "incomplete export")
    return samples, steps


@torch.no_grad()
def validate(policy, vocab, rows, steps):
    rows_per_batch = 16
    total = 0.
    engine_responses = 0
    for i in range(0, len(rows), rows_per_batch):
        piece = rows[i:i+rows_per_batch]
        batch = collate(piece, vocab, "cpu")
        logits, values = policy(**batch)
        keep = batch["act_keep"]
        require(torch.isfinite(logits[keep]).all() and torch.isfinite(values).all(), "non-finite output")
        require(torch.isneginf(logits[~keep]).all(), "padding not masked")
        idx, probs, _ = policy.choose(batch, greedy=True)
        require((probs[~keep] == 0).all() and torch.allclose(probs.sum(-1), torch.ones(len(piece))),
                "invalid probabilities")
        for offset, prediction in enumerate(idx.tolist()):
            step = steps[i + offset]
            reply = response_for(step["candidates"], prediction)
            require(reply["chosen_action_index"] == step["candidates"][prediction]["engine_index"],
                    "invalid engine response")
            engine_responses += 1
        total += loss_for(policy, piece, vocab).item() * len(piece)
    return dict(rows=len(rows), legal_predictions=engine_responses, loss=total / len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Re-simulate each seed twice")
    parser.add_argument("--live", action="store_true", help="Also exercise the policy through real RPCs")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train, train_steps = prepare(1729, args.replay)
    holdout, holdout_steps = prepare(1730, args.replay)
    vocab = collect_vocab(train)
    cfg = Config(len(vocab)+2)
    policy = EntityPolicy(cfg).cpu()
    # One batch spread across one fixture. No epochs or checkpoint files.
    samples = train[::7]
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4)
    opt.zero_grad(set_to_none=True)
    before = loss_for(policy, samples, vocab)
    before.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
    require(norm.item() > 0 and torch.isfinite(before), "no usable gradient")
    initial = policy.policy[0].weight.detach().clone()
    opt.step()
    delta = (policy.policy[0].weight.detach() - initial).abs().max().item()
    require(delta > 0, "optimizer did not update policy")
    policy.eval()
    with torch.no_grad():
        after = loss_for(policy, samples, vocab)
        require(torch.isfinite(after), "non-finite updated loss")
    buf = io.BytesIO()
    torch.save(dict(schema=SCHEMA_VERSION, config=asdict(cfg), vocab=vocab, state_dict=policy.state_dict()), buf)
    buf.seek(0)
    loaded, saved_vocab = load_model(buf)
    require(vocab == saved_vocab, "vocabulary round trip")
    original = OriginalPolicy(cfg).eval()
    original.load_state_dict(loaded.state_dict())
    with torch.no_grad():
        for group in (train, holdout):
            for start in range(0, len(group), 16):
                batch = collate(group[start:start+16], vocab)
                require("extra_targets" not in batch, "expected v1-compatible fixture")
                expected = policy(**batch)
                for model in (loaded, original):
                    for a, b in zip(expected, model(**batch)):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
    rows = train + holdout
    stats = dict(
        purpose="CPU wiring check only", python=platform.python_version(), torch=torch.__version__,
        device=str(next(loaded.parameters()).device), rules="v7.2.0", fixture_gitcg="0.22.1", gitcg=version("gitcg"),
        replays_per_fixture=2 if args.replay else 0, trace_sha256=HASHES,
        candidates=dict(Counter(a["verb"] for r in rows for a in r["legal_actions"])),
        chosen=dict(Counter(r["legal_actions"][r["chosen"]]["verb"] for r in rows)),
        optimizer_steps=1, batch_rows=len(samples), vocab_entries=len(vocab), update_seed=1729,
        holdout_unknown_ids=sorted(collect_vocab(holdout).keys() - vocab.keys()),
        loss_before=before.item(), loss_after=after.item(), grad_norm=norm.item(),
        max_policy_weight_change=delta, original_output_equal=True, checkpoint="in memory only",
        fixture_1729=validate(loaded, vocab, train, train_steps),
        holdout_1730=validate(loaded, vocab, holdout, holdout_steps))
    if args.live:
        from .live import play
        stats["live"] = play(loaded, vocab)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (OUTPUT / "report.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
