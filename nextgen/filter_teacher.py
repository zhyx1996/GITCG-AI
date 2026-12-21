"""Filter local demonstrations into policy-teacher and value archives."""
import argparse
import json
from pathlib import Path
import zlib

from teacher.view import compact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--teacher-out", type=Path, required=True)
    parser.add_argument("--value-out", type=Path, required=True)
    args = parser.parse_args()
    source_info = json.loads((args.source / "games.json").read_bytes())
    args.teacher_out.mkdir(parents=True, exist_ok=False)
    args.value_out.mkdir(parents=True, exist_ok=False)
    teacher_games = []
    value_games = []
    for game in source_info["games"]:
        rows = json.loads(zlib.decompress((args.source / game["file"]).read_bytes()))
        teacher = [row for row in rows if row.get("teacher_agent") == "expert"]
        value = [{key: value for key, value in row.items()
                  if key not in ("teacher_agent", "teacher_method")} for row in rows]
        for target, selected in ((args.teacher_out, teacher), (args.value_out, value)):
            (target / game["file"]).write_bytes(zlib.compress(compact(selected).encode(), 1))
        teacher_games.append(dict(game, rows=len(teacher)))
        value_games.append(dict(game, rows=len(value)))
    for target, games in ((args.teacher_out, teacher_games), (args.value_out, value_games)):
        target_info = dict(source_info, games=games)
        (target / "games.json").write_text(compact(target_info), "utf8")
    print("teacher rows", sum(game["rows"] for game in teacher_games))
    print("value rows", sum(game["rows"] for game in value_games))


if __name__ == "__main__":
    main()
