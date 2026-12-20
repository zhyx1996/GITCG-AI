"""Parser for the text-only TCG strategies published in BetterGI's repo/tcg."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
STRATEGY_DIR = ROOT / "data" / "bettergi" / "tcg"

@dataclass(frozen=True)
class PlannedMove:
    character: str
    skill: int

@dataclass(frozen=True)
class BetterGIStrategy:
    name: str
    characters: tuple[str, ...]
    moves: tuple[PlannedMove, ...]
    source: str
    share_code: str | None = None

_CHARACTER = re.compile(r"^角色\d+\s*=\s*([^|{]+)")
_MOVE = re.compile(r"^([^\s]+)\s+使用\s+技能([1234])")

def parse_strategy(path: Path) -> BetterGIStrategy:
    characters: list[str] = []
    moves: list[PlannedMove] = []
    share_code = None
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line.startswith("//") and "shareCode=" in line:
            share_code = line.split("shareCode=", 1)[1].strip()
            continue
        match = _CHARACTER.match(line)
        if match:
            characters.append(match.group(1).strip())
            continue
        match = _MOVE.match(line)
        if match:
            moves.append(PlannedMove(match.group(1), int(match.group(2))))
    if not characters:
        raise ValueError(f"strategy has no characters: {path}")
    name = re.sub(r"^\d+\.", "", path.stem)
    return BetterGIStrategy(name, tuple(characters), tuple(moves), str(path.relative_to(ROOT)), share_code)

def load_strategies() -> dict[str, BetterGIStrategy]:
    result = {}
    for path in sorted(STRATEGY_DIR.glob("[0-9]*.txt")):
        strategy = parse_strategy(path)
        result[strategy.name] = strategy
    return result
