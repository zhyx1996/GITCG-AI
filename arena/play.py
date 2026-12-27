"""Single-table local human vs Transformer, using Piovium's interactive RPC client."""
import os
os.environ.setdefault("GITCG_RULES", "v7.3.0")
import argparse
from collections import Counter
from hashlib import sha256
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue, Empty
from secrets import randbelow, token_hex
from tempfile import TemporaryDirectory
from threading import Event, Thread, Lock
import traceback

from gitcg import thread_initialize, thread_cleanup
from gitcg.proto.rpc_pb2 import Response
from google.protobuf.json_format import MessageToDict, ParseDict, ParseError
from .match import match, SELECTABLE_DECKS
from .studio import module
from .play_assets import adapt, image
from teacher.view import load_cards


def wire(msg):
    """Match ts-proto's discriminated unions, including nested action previews."""
    data = MessageToDict(msg, always_print_fields_with_no_presence=True, use_integers_for_enums=True)
    def visit(obj, desc):
        for field in desc.fields:
            key = field.json_name
            if key not in obj:
                continue
            sub = field.message_type
            if sub and not sub.GetOptions().map_entry:
                for child in obj[key] if field.is_repeated else [obj[key]]:
                    visit(child, sub)
            group = field.containing_oneof
            if group and not group.name.startswith("_"):
                obj[group.name] = {"$case": key, "value": obj.pop(key)}
    visit(data, msg.DESCRIPTOR)
    return data


class Table:
    def __init__(self, output=Path("runs/human")):
        from .recording import enabled
        self.save = enabled()
        self.output = output
        self.id = token_hex(16)
        self.closed = Event()
        self.answers = Queue()
        self.events = Queue()
        self.serial = 0
        self.waiting = None
        self.lock = Lock()
        self.opening = []

    def close(self):
        self.closed.set()
        self.answers.put(None)

    def on_notify(self, notification):
        try:
            self.recorder.on_notify(notification)
            self.events.put(dict(notify=wire(notification)))
        except Exception:
            traceback.print_exc()
            self.on_io_error("notification")

    def on_io_error(self, error):
        if not self.closed.is_set():
            print(str(error)[:200], flush=True)
            self.events.put(dict(error="模拟器未接受操作，请重新开局"))
            self.close()

    def _on_rpc(self, request):
        try:
            if not self.closed.is_set():
                self.serial += 1
                data = wire(request)
                self.waiting = (self.serial, data["request"]["$case"])
                self.events.put(dict(serial=self.serial, rpc=data))
                reply = self.answers.get(timeout=1800)
                if reply is None:
                    return Response()
                if request.HasField("action"):
                    valid = [i for i, a in enumerate(request.action.action) if a.validity == 0]
                    self.choice = valid.index(reply.action.chosen_action_index)
                    # Record the same observation and preview labels as the model.
                    # The engine receives the player's exact payment, never the suggested one.
                    self.recorder.on_action(request.action)
                    if self.recorder.errors:
                        raise ValueError(self.recorder.errors)
                    self.recorder.pending[-1]["provenance"]["used_dice"] = list(reply.action.used_dice)
                else:
                    self.opening.append(dict(serial=self.serial, response=wire(reply)))
                return reply
        except Exception:
            traceback.print_exc()
            self.on_io_error("timeout or invalid RPC")
        return Response()

    def submit(self, data):
        with self.lock:
            answer = data["response"]
            if self.closed.is_set() or self.waiting != (data["serial"], answer["$case"]):
                raise ValueError("stale")
            response = ParseDict({answer["$case"]: answer["value"]}, Response(), ignore_unknown_fields=True)
            self.waiting = None
            self.answers.put(response)

    def run(self, decks, checkpoint):
        thread_initialize()
        try:
            with TemporaryDirectory() as tmp:
                digest = sha256(checkpoint.read_bytes()).hexdigest()
                preparation = []
                result, rows = match(["human", "transformer"], decks, randbelow(2**30),
                                     Path(tmp)/"play", checkpoint=checkpoint, headless=True,
                                     human=self, preview_labels=True, preparation_out=preparation,
                                     record_order=True)
                if self.closed.is_set():
                    return
                if not self.save:
                    self.events.put(dict(end=result["winner"],saved=False))
                    return
                folder = self.output / self.id
                folder.mkdir(parents=True)
                if preparation:
                    with (folder/"preparation.jsonl").open("x", encoding="utf8") as stream:
                        for row in preparation:
                            stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                result.update(game_id=self.id, checkpoint_sha256=digest, human_seat=0,
                              engine="gitcg", opening_and_choices=self.opening)
                with (folder/"decisions.jsonl").open("x",encoding="utf8") as out:
                    for row in rows:
                        p = row["provenance"]
                        p["game"] = self.id
                        p["model"] = "human" if p["seat"] == 0 else checkpoint.parent.name
                        p.pop("prompt_version", None)
                        row["outcome"] = (.5 if result["winner"] is None else
                                          float(result["winner"] == p["seat"]))
                        out.write(json.dumps(row, ensure_ascii=False)+"\n")
                (folder/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
                self.events.put(dict(end=result["winner"],saved=True))
        except Exception:
            if not self.closed.is_set():
                traceback.print_exc()
                self.events.put(dict(error="对局异常，请重新开局"))
        finally:
            self.close()
            thread_cleanup()


def serve(port, checkpoint):
    from .mcp_server import default_checkpoint
    def selected():
        return checkpoint or default_checkpoint()
    if not selected().is_file():
        raise FileNotFoundError(selected())
    cards = load_cards()
    from nextgen.catalog import ASSETS, definitions
    archive = ASSETS / "piovium-7.3.tar.gz"
    definitions73 = definitions(archive) if archive.exists() else {}
    lists = {}
    for name, deck in SELECTABLE_DECKS.items():
        items = []
        for key, count in Counter(deck["cards"]).items():
            text = definitions73[key][0] if key in definitions73 else cards.get(str(key), str(key))
            items.append(dict(name=text.split()[0], count=count, legend="*Legend" in text.split("。")[0]))
        lists[name] = items
    decks = {k: d.get("names") or [cards.get(str(c),str(c)).split()[0] for c in d["characters"]]
             for k,d in SELECTABLE_DECKS.items()}
    static = {"/": ("text/html", Path(__file__).with_suffix(".html").read_bytes()),
              "/ui.js": ("text/javascript", adapt(module("0.23.0"),port))}
    lock = Lock()
    current = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send_data(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type",kind+"; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","private, max-age=86400" if kind.startswith("image/") else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/decks":
                self.send_data("application/json",json.dumps(dict(decks=decks,lists=lists,recordingControl=True,model=selected().parent.name)).encode())
            elif self.path in static:
                self.send_data(*static[self.path])
            elif self.path.startswith("/assets/") and (hit := image(self.path)):
                self.send_data(*hit)
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal current
            origin = f"http://127.0.0.1:{port}"
            if self.headers.get("Origin") != origin or self.headers.get("Content-Type") != "application/json":
                return self.send_error(403)
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n <= 8192:
                    raise ValueError()
                body = json.loads(self.rfile.read(n))
                if self.path == "/start":
                    pair = [SELECTABLE_DECKS[body[k]] for k in ("me","bot")]
                    with lock:
                        if current:
                            current.close()
                        current = t = Table()
                        Thread(target=t.run,args=(pair,selected()),daemon=True).start()
                    result = dict(id=t.id,saving=t.save)
                else:
                    t = current
                    if not t or t.id != body["id"]:
                        return self.send_error(409)
                    result = {}
                    if self.path == "/next":
                        try:
                            result = t.events.get(timeout=10)
                        except Empty:
                            if t.closed.is_set():
                                result = dict(error="对局已关闭")
                    elif self.path == "/answer":
                        t.submit(body)
                    elif self.path == "/stop":
                        t.close()
                    else:
                        return self.send_error(404)
            except (ValueError, KeyError, TypeError, AttributeError, ParseError):
                return self.send_error(400)
            self.send_data("application/json",json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        print(f"http://127.0.0.1:{port}",flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8798)
    p.add_argument("--checkpoint",type=Path)
    args = p.parse_args()
    serve(args.port,args.checkpoint)
