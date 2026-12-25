"""Compare decoded match records with manually observed visible fields."""
import argparse
import json
from pathlib import Path

from .gcg_service import Board


def compare(records, checks):
    board = Board()
    results = []
    for line, record in enumerate(records, 1):
        state = board.feed(record)
        for path, expected in checks.get(str(line), {}).items():
            value = state
            try:
                for key in path.split('.'):
                    value = value[int(key)] if isinstance(value, list) else value[key]
            except (KeyError, IndexError, TypeError):
                result, value = 'missing', None
            else:
                result = 'match' if value == expected else 'mismatch'
            results.append(dict(line=line, path=path, expected=expected, actual=value, result=result))
    if not results or len(results) != sum(map(len, checks.values())):
        raise ValueError('empty checks or reference outside replay')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('checks', type=Path)
    args = parser.parse_args()
    with args.replay.open(encoding='utf-8-sig') as stream:
        rows = compare(map(json.loads, stream), json.loads(args.checks.read_bytes()))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    raise SystemExit(int(any(r['result'] != 'match' for r in rows)))
