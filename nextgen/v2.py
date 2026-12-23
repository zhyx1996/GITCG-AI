"""Create a fresh V2 or reproduce the earlier H1-compatible prototype."""
import argparse
from pathlib import Path

import torch

from .policy import Policy
from .preview import PreviewHead
from .ledger_policy import LedgerPolicy


def initialize(source):
    model = Policy()
    model.restore(source / "best.pt")
    head = PreviewHead(model.cfg.width)
    head.load_state_dict(torch.load(source / "best-head.pt", map_location="cpu", weights_only=True))
    model.enable_v2(head)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs/h1-10000"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-prototype", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/v2/initial.pt" if args.legacy_prototype else "runs/v2-ledger/initial.pt")
    torch.manual_seed(42)
    model = initialize(args.source) if args.legacy_prototype else LedgerPolicy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    print(args.output, sum(parameter.numel() for parameter in model.parameters()))


if __name__ == "__main__":
    main()
