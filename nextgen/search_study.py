"""Offline width comparison and paired-world policy improvement. No online training."""
import argparse
import json
import statistics
import time
import zlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .policy import Config
from .v33 import V33Policy, hand_batch


def compact_policy():
    model = V33Policy(cfg=Config(width=256, heads=8, layers=8, dropout=0.))
    model.enable_direct_inputs()
    model.enable_public_step()
    return model


def distillation_loss(student, prior, indices, returns, beta=1., regret_weight=0.):
    """One decision. Each row of returns compares the same actions in one world."""
    if student.ndim != 1 or prior.shape != student.shape or indices.ndim != 1:
        raise ValueError("expected one decision")
    if (returns.ndim != 2 or not returns.shape[0] or returns.shape[1] != indices.numel()
            or indices.numel() < 2 or indices.unique().numel() != indices.numel()
            or not torch.isfinite(returns).all() or beta < 0 or regret_weight < 0):
        raise ValueError("invalid paired search results")
    with torch.no_grad():
        values = returns.float().mean(0)
        selected = prior.index_select(0, indices)
        if not torch.isfinite(selected).all():
            raise ValueError("masked action in search")
        target = prior.softmax(0)
        target[indices] = target[indices].sum() * (selected + beta * values).softmax(0)
    valid = prior.isfinite()
    log_probs = student[valid].log_softmax(0)
    kl = F.kl_div(log_probs, target[valid], reduction="sum")
    regret = (student.index_select(0, indices).softmax(0) * (values.max() - values)).sum()
    return kl + regret_weight * regret, target


@torch.inference_mode()
def benchmark(root):
    from agents.inference import Inference
    teacher = Inference(42, root / "policy-16.pt")
    if teacher.device.type != "cpu":
        raise ValueError("CPU comparison only")
    rows = []
    for path in sorted((root / "batch-16").glob("*.json.z"))[:8]:
        game = json.loads(zlib.decompress(path.read_bytes()))
        rows.extend([row for row in game["actions"] if row["phase"] == "action"][:4])
    inputs = hand_batch(rows, teacher.catalog)
    models = [teacher.policy, compact_policy().eval()]
    timings = [[], []]
    for iteration in range(8):
        for index in (iteration % 2, 1 - iteration % 2):
            start = time.perf_counter()
            logits = models[index](**inputs)[0]
            elapsed = time.perf_counter() - start
            if not torch.equal(logits.isfinite(), inputs["pay_keep"]):
                raise ValueError("invalid candidate mask")
            if iteration >= 2:
                timings[index].append(elapsed)
    for model, samples in zip(models, timings):
        print(model.cfg.width, sum(param.numel() for param in model.parameters()),
              len(rows), "rows", round(1000 * statistics.median(samples), 2), "ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="local PPO-05 training directory with trajectories")
    benchmark(parser.parse_args().root)
