#!/usr/bin/env python3
"""Verify the fixed materials required by the current capture sidecar build.

These are public protocol materials tracked by GGScanner at its pinned commit.
They are not account credentials or per-session capture keys. This check rejects
drift without printing file contents.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "keys/gi.json": "e0e1fcbfb6aa5d727367a60574b7688a4da14abe12c5a3bdad3a7fc87c694d18",
    "vendor/auto-artifactarium/keys/private_key_4.pem":
        "c43fafade9dbc63440339fab24fa19d5ae78bc69e60d66ee956d951d6ff6392f",
    "vendor/auto-artifactarium/keys/private_key_5.pem":
        "6a3fbd53387f9d13230f8558e40df18ad3a8fc11fc23da83a202eedc3bd70ce3",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors = []
    for relative, expected in FILES.items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing {relative}")
            continue
        actual = digest(path)
        if actual != expected:
            errors.append(f"hash mismatch {relative}: {actual}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"verified {len(FILES)} fixed capture materials")


if __name__ == "__main__":
    main()
