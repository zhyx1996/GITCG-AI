"""Local recommendations and optional single-game execution bridge."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import time

from .bgi_launcher import GROUP, inspect_install, running
from .gcg_candidates import Rules, capture_engine, model_row
from .gcg_service import Board

ADDRESS = ("127.0.0.1", 18763)
WAIT = "等待新的玩家视角快照"


def suggestion(row, engine, names, selected=None, detail=None):
    import torch
    from .advice_policy import score_actions
    meta = row["_capture_meta"]
    # The opponent's dice count alone is the expected player view.
    if meta.get("skipped_numbers") or set(meta.get("warnings", [])) - {"dice_opponent_count_only"}:
        return "局势有缺失或规则警告，暂停建议"
    actions = row["legal_actions"]
    if not actions:
        return "等待己方行动和可用候选"
    with torch.inference_mode():
        actions, scores, value = score_actions(row, engine)
        if not torch.isfinite(scores).all():
            return "评分异常，暂停建议"
        action = actions[scores.argmax().item()]
    if selected is not None:
        selected.append(action)
    if detail is not None:
        detail["top"] = [describe(actions[i], row, names) for i in scores.argsort(descending=True,stable=True)[:3].tolist()]
        if value is not None and torch.isfinite(value):
            detail["value"] = float(value.sigmoid())
    label = describe(action, row, names)
    return f"第{meta['round']}回合 #{meta['seq']} 建议（候选不完整） {label}"


def describe(action, row, names, *, used_dice=None):
    refs = {e["ref"]: str(e.get("card_id", "")) for e in row["entities"]}

    def name(key):
        return names.get(key, key).split(" ")[0]
    key = (action.get("action_id") or "").split("/")[-1]
    verb = action["verb"]
    label = {"use_skill": "使用技能", "play_card": "打出", "switch": "切换",
             "tune": "调和", "end_round": "结束回合"}.get(verb, verb)
    if key:
        label += " " + name(key)
    if verb == "tune":
        label += " " + name(refs.get(action.get("source"), "?")) + " " + str(action.get("element", ""))
    for target in [action.get("target"), *action.get("extra_targets", [])]:
        if target:
            label += " → " + name(refs.get(target, target))
    faces = dict(cryo="冰", hydro="水", pyro="火", electro="雷", anemo="风",
                 geo="岩", dendro="草", omni="万能")
    if used_dice is None:
        paid = {face: action.get("features", {}).get("payment_" + face, 0) for face in faces}
    else:
        from bridge import ELEMENTS
        paid = {face: used_dice.count(i) for i,face in enumerate(ELEMENTS, 1)}
    cost = [f"{n}{faces[face]}" for face,n in paid.items() if n]
    if cost:
        label += "（用" + "、".join(cost) + "）"
    return label


class Reader:
    def __init__(self, path, rules, engine, names):
        self.path, self.rules, self.engine, self.names = path, rules, engine, names
        self.board = None
        self.identity, self.offset = self.position()
        self.message = WAIT
        self.updated = 0
        self.detail = {}
        self.execution = None
        self.archive = None

    def position(self):
        try:
            stat = self.path.stat()
            return stat.st_ino, stat.st_size
        except FileNotFoundError:
            return None, 0

    def poll(self):
        identity, size = self.position()
        if identity != self.identity or size < self.offset:
            if self.execution and self.board is not None:
                self.execution.stopped=True
            self.detail = {}
            self.identity, self.offset, self.board, self.message = identity, 0, None, WAIT
        if identity is None or size == self.offset:
            if self.message != WAIT and time.monotonic() - self.updated > 20:
                self.detail = {}
                return "数据暂未更新，等待新消息"
            return self.message
        state = None
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("invalid record")
                    if "duel" in data:
                        self.board = Board()
                        state = None
                        if self.execution:
                            self.execution.reset(self.board)
                    if self.board is not None:
                        if self.archive:
                            self.archive.record("before",self.board,data)
                        update = self.board.feed(data)
                        if self.archive:
                            self.archive.record("after",update)
                        if self.execution:
                            self.execution.offer = None
                            if update:
                                self.execution.observe(update)
                        state = update or state
                except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                    if self.execution:
                        self.execution.stopped=True
                    self.detail = {}
                    self.board = state = None
                    self.message = WAIT
        if state:
            self.message = WAIT
            self.updated = time.monotonic()
            self.detail = dict(board=state["visible"], seq=state["seq"])
            if state["winner"] is not None:
                self.board = None
                self.message = "本局结束"
            else:
                row = model_row(self.board, state, self.rules)
                selected = []
                self.message = suggestion(row, self.engine, self.names, selected, self.detail)
                if self.execution:
                    self.execution.publish(row, selected[0] if selected else None)
                    if not self.execution.current() and not self.execution.pending:
                        self.message += "（无可靠操作，等待手动处理）"
        return self.message


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/advice" or self.headers.get("Host") != f"{ADDRESS[0]}:{ADDRESS[1]}":
            self.send_error(404)
            return
        x = getattr(self.server, "execution", None)
        self.reply(dict(record_error=self.server.reader.archive.error, execution=x is not None, detail=self.server.reader.detail, model=self.server.model, message=self.server.message, decision_ready=False,
                        command=x.current() if x else None, confirmed=x.confirmed if x else None,
                        pending=x.pending[0]["id"] if x and x.pending else None,
                        seq=x.board.seq if x and x.board else None,
                        stopped=bool(x and x.stopped)))

    def do_POST(self):
        x = getattr(self.server, "execution", None)
        if (not x or self.path != "/advice" or self.headers.get("Host") != "127.0.0.1:18763"
                or self.headers.get("Origin") or self.headers.get("Content-Length")!="32"):
            self.send_error(403)
            return
        self.connection.settimeout(2)
        key=self.rfile.read(32).decode("ascii",errors="replace")
        try:
            self.server.reader.poll()
            self.reply(dict(ok=x.claim(key)))
        except Exception:
            x.stopped=True
            self.reply(dict(ok=False))

    def reply(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def launch_group(exe):
    _, group, _, state, permission = inspect_install(exe.resolve())
    if not group.exists() or state != "ready" or not permission:
        print("建议组未就绪，仅运行本地服务")
        return
    if running():
        print("BetterGI 已打开，请在调度器中启动独立建议组")
        return
    subprocess.Popen([str(exe.resolve()), "--startGroups", GROUP], cwd=exe.parent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs/gcg-service/player-snapshots.jsonl"))
    parser.add_argument("--bettergi", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--execute-pve", action="store_true")
    args = parser.parse_args()
    if args.execute_pve and args.source != Path("runs/gcg-service/player-snapshots.jsonl"):
        parser.error("execution requires default live input")
    os.environ["GITCG_RULES"] = "v7.3.0"
    from .mcp_server import default_checkpoint
    checkpoint = args.checkpoint or default_checkpoint()
    with HTTPServer(ADDRESS, Handler) as server, Rules() as rules:
        server.timeout = .25
        server.message = WAIT
        reader = Reader(args.source, rules, None, json.loads(Path("teacher/cards.json").read_bytes()))
        from .recording import GameArchive
        reader.archive = GameArchive(rules,args.execute_pve)
        server.reader = reader
        server.model = checkpoint.parent.name + "/" + checkpoint.name
        if args.execute_pve:
            from .bgi_execution import Execution
            server.reader = reader
            server.execution = reader.execution = Execution()
            print("已启用单局执行，仅限手动进入 NPC 对局", flush=True)
        reader.engine = capture_engine(checkpoint)
        print(checkpoint, reader.engine.device, WAIT, "Ctrl+C 停止", flush=True)
        if args.bettergi:
            launch_group(args.bettergi)
        while True:
            try:
                msg = reader.poll()
            except Exception as exc:
                if reader.execution:
                    reader.execution.stopped=True
                reader.detail = {}
                reader.board = None
                reader.message = WAIT
                msg = "读取失败，等待下一局 " + type(exc).__name__
            if msg != server.message:
                server.message = msg
                print(msg, flush=True)
            server.handle_request()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
