"""Local dashboard. No install, game injection or global configuration."""
import json
import os
import secrets
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from . import recording
from nextgen.opponent import completed
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"runs"
BGE = RUN/"bge-formal01"
PY = ROOT/".venv/Scripts/python.exe"
KEY = secrets.token_urlsafe(24)
children = {}
weights = [RUN/"v2-multi-01-last/last.pt", RUN/"v2-multi-01/best.pt", RUN/"v2-multi-01/policy-00.pt"]
cards = json.loads((ROOT/"teacher/cards.json").read_bytes())


def current_weights():
    latest = completed(RUN)
    return [latest, *weights[1:]] if latest and len(weights) == 3 else weights


def review(game):
    from .bgi_advisor import describe
    if len(game)!=32 or any(c not in "0123456789abcdef" for c in game):
        raise ValueError("无效记录")
    moves = []
    for row in rows(RUN/"human"/game/"decisions.jsonl"):
        meta = row["provenance"]
        action = row["legal_actions"][row["chosen"]]
        moves.append([meta["round"],"我方" if meta["seat"]==0 else "AI",
                      describe(action,row,cards,used_dice=meta.get("used_dice",[])),len(meta.get("used_dice",[]))])
    return moves


def format_board(board):
    for side in ("self","opponent"):
        for e in board.get(side,[]):
            key = str(e.get("card_id") or "")
            e["name"] = cards.get(key,key).split(" ")[0]
    return board
local = build_opener(ProxyHandler({}))


def fetch(url):
    try:
        with local.open("http://127.0.0.1:"+url,timeout=.45) as response:
            data = json.load(response)
            if not isinstance(data,dict):
                return {}
            if url.endswith("/decks") and not (isinstance(data.get("decks"),dict) and data.get("model")):
                return {}
            if url.endswith("/advice") and not isinstance(data.get("message"),str):
                return {}
            return data
    except (OSError,ValueError):
        return {}


def rows(path):
    if path.is_file():
        for line in path.read_bytes().splitlines():
            try:
                item = json.loads(line)
                if isinstance(item,dict):
                    yield item
            except ValueError:
                continue


def training_progress(root):
    cycles = sorted(root.glob("v33-ppo-[0-9][0-9]"), reverse=True)
    for name in [*(p.name for p in cycles), "v33-hand-01", "v32-c2-01", "v3-online-full01"]:
        folder = root / name
        if not (folder / "environment.json").is_file():
            continue
        try:
            total = int(json.loads((folder / "environment.json").read_bytes())["rounds"]) * 256
            path = folder / "metrics.json"
            metrics = json.loads(path.read_bytes()) if path.is_file() else []
            done = int(metrics[-1]["games"]) if metrics else 0
            return name, done, total
        except (OSError, KeyError, ValueError, TypeError, IndexError):
            return name, None, None
    return "PPO", None, None


def state():
    arena = fetch("8801/decks")
    names = {"moonbloom":"月绽放","kaveh":"五秘传卡维","bench":"班尼特 / 刻晴 / 可莉"}
    for key,team in arena.get("decks",{}).items():
        if isinstance(team,list):
            names.setdefault(key," / ".join(map(str,team)))
    games = []
    ids = []
    for f in sorted((RUN/"human").glob("*/report.json"),key=lambda f:-f.stat().st_mtime):
        try:
            r = json.loads(f.read_bytes())
            seat = r.get("human_seat",0)
            if seat not in (0,1) or "winner" not in r or r["winner"] not in (0,1,-1,None) or len(r["decks"])!=2:
                continue
            games.append([datetime.fromtimestamp(f.stat().st_mtime).strftime("%m/%d %H:%M"),
                          *(names.get(k,k) for k in (r["decks"][seat],r["decks"][1-seat])),r["rounds"],
                          "胜利" if r["winner"]==seat else "失败" if r["winner"] in (0,1) else "平局"])
            ids.append(f.parent.name)
        except (ValueError,OSError,KeyError,IndexError,TypeError):
            continue
    arms = []
    for name,label in zip(("frozen","last2","full"),("冻结原版","微调末两层","全参数微调")):
        folder = BGE/name
        m = list(rows(folder/"metrics.jsonl"))
        matches = list((folder/"matches").glob("*.json"))
        wins = sum(bool(row["won"]) for f in matches for row in rows(f) if "won" in row)
        arms.append([label,m[-1]["epoch"] if m else None,next((x["preview_loss"] for x in m if x["part"]=="test"),None),len(matches),wins])
    advice = fetch("18763/advice")
    warm = list(rows(RUN/"v3-warm-full01/metrics.jsonl"))
    stage, done, total = training_progress(RUN)
    detail = advice.get("detail") or {}
    format_board(detail.get("board",{}))
    archives = []
    for path in sorted((RUN/"game-records").glob("*/report.json"),key=lambda p:-p.stat().st_mtime):
        try:
            record = json.loads(path.read_bytes())
            archives.append([datetime.fromtimestamp(path.stat().st_mtime).strftime("%m/%d %H:%M"),
                    "BetterGI 模式" if record["mode"]=="bettergi-enabled" else "建议模式",
                    record["rounds"],record["frames"],record["samples"],
                    {1:"胜利",0:"失败"}.get(record["result"],"未知")])
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return dict(oldArena=bool(arena and not arena.get("recordingControl")),recording=recording.enabled(),archives=archives,recordError=advice.get("record_error"),execution=bool(advice.get("execution")),stopped=bool(advice.get("stopped")),
                pending=bool(advice.get("pending")),detail=detail,ids=ids,advisorModel=advice.get("model"),
                weights={str(i):p.parent.name+"/"+p.name for i,p in enumerate(current_weights()) if p.is_file()},games=games,arms=arms,model=arena.get("model"),decks=len(arena.get("decks",{})),
                advice=advice.get("message"),source=(RUN/"gcg-service/player-snapshots.jsonl").is_file(),
                owned=[k for k,p in children.items() if p.poll() is None],
                warm=[x["valid"]["cosine_error"] for x in warm],
                stage=stage,batches=done,total=total,
                errors=[k for k,p in children.items() if p.poll() not in (None,0)])


def action(name, dashboard=None):
    if name in ("save-on","save-off"):
        recording.configure(name=="save-on")
        return "已更新，新对局生效"
    if name=="archives":
        folder = RUN/"game-records"
        folder.mkdir(parents=True,exist_ok=True)
        os.startfile(folder)
        return "已打开游戏记录目录"
    if name=="overlay":
        old = children.get("overlay")
        if old and old.poll() is None:
            return "建议小窗已打开"
        with (RUN/"desktop-overlay.log").open("wb") as log:
            children["overlay"] = subprocess.Popen([PY,"-m","arena.overlay"],cwd=ROOT,
                env=dict(os.environ,PYTHONUTF8="1",PIOVIUM_DASHBOARD=dashboard or ""),
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        return "正在打开置顶建议小窗"

    if name.startswith("review-"):
        return review(name[7:])
    if name=="link":
        from .bgi_launcher import detect,inspect_install,running
        from .bgi_advisor import launch_group
        exe = detect()
        _,group,_,status,permission = inspect_install(exe)
        if not group.exists() or status!="ready" or not permission:
            return "建议脚本、专用组或 HTTP 授权未就绪，未修改配置"
        if not fetch("18763/advice"):
            return "请先启动实时建议"
        if running():
            return "BetterGI 已运行，请在调度器中选择七圣召唤AI"
        launch_group(exe)
        return "已请求启动 BetterGI 建议组"
    if name=="check":
        result = subprocess.run([PY,"-m","arena.bgi_launcher","check"],cwd=ROOT,
            capture_output=True,encoding="utf8",env=dict(os.environ,PYTHONUTF8="1"),
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=35)
        return result.stdout or result.stderr
    if name in ("history","logs"):
        folder = RUN/"human" if name=="history" else RUN
        folder.mkdir(exist_ok=True)
        os.startfile(folder)
        return "已打开文件夹"
    if name=="stop":
        proc = children.get("advisor")
        if not proc or proc.poll() is not None:
            return "本窗口没有运行中的建议服务，外部服务请从原启动端停止"
        if proc and proc.poll() is None:
            subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        children.pop("advisor",None)
        return "建议服务已停止"
    checkpoint = None
    pve = name.startswith("pve-")
    if pve:
        from .bgi_launcher import detect,inspect_install,running
        exe = detect()
        _,group,_,status,permission = inspect_install(exe)
        if not group.exists() or status!="ready" or not permission:
            return "未启动自动打牌。需要先安装项目脚本、七圣召唤AI组并在 BetterGI 授予 JS HTTP 权限。"
        name = "advisor-"+name[4:]
    if name.startswith("advisor-"):
        index = name[8:]
        if index not in {str(i) for i,p in enumerate(current_weights()) if p.is_file()}:
            raise ValueError("模型不可用")
        checkpoint = current_weights()[int(index)]
        name = "advisor"
    cmd,url = {"arena":(["arena.play","--port","8801"],"8801/decks"),
               "advisor":(["arena.bgi_advisor"],"18763/advice")}[name]
    if fetch(url) or (name in children and children[name].poll() is None):
        return "已有服务正在运行，请先停止原服务再切换模式"
    if pve:
        cmd.extend(["--execute-pve","--bettergi",str(exe)])
    if checkpoint:
        cmd.extend(["--checkpoint",str(checkpoint)])
    with (RUN/("desktop-"+name+".log")).open("wb") as log:
        children[name] = subprocess.Popen([PY,"-u","-m",*cmd],cwd=ROOT,stdout=log,stderr=log,
            env=dict(os.environ,PYTHONUTF8="1",GITCG_RULES="v7.3.0"),stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
    if pve:
        return "单局执行启动中。BetterGI 已打开，请手动运行七圣召唤AI组" if running() else "启动中，模型加载后将请求启动七圣召唤AI组"
    return "正在启动服务，请稍候"


class Handler(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.headers.get("Host")!=self.server.host or self.path!="/"+KEY:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(Path(__file__).with_suffix(".html").read_bytes())

    def do_POST(self):
        if (self.headers.get("Host")!=self.server.host or self.headers.get("Origin")!="http://"+self.server.host
            or self.path!="/"+KEY or not self.headers.get("X-Action")):
            return self.send_error(403)
        self.server.last = time.monotonic()
        name = self.headers["X-Action"]
        try:
            data = state() if name=="state" else dict(message=action(name,"http://"+self.server.host+"/"+KEY))
        except Exception as exc:
            data = dict(message=str(exc))
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        try:
            self.wfile.write(json.dumps(data).encode())
        except ConnectionError:
            pass


if __name__=="__main__":
    RUN.mkdir(exist_ok=True)
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        server.host = "127.0.0.1:"+str(server.server_port)
        server.timeout = 2
        server.last = time.monotonic()
        url = "http://"+server.host+"/"+KEY
        edge = Path(os.environ.get("ProgramFiles(x86)",""))/"Microsoft/Edge/Application/msedge.exe"
        if "--test" in sys.argv:
            print(url,flush=True)
        elif edge.exists():
            subprocess.Popen([edge,"--app="+url,"--window-size=1150,790"])
        else:
            webbrowser.open(url)
        while time.monotonic()-server.last<180 or (
                "overlay" in children and children["overlay"].poll() is None):
            server.handle_request()
        action("stop")
