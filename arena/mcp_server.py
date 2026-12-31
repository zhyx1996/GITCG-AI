"""One local Piovium seat per MCP stdio process."""
import argparse
import os

if __name__ == "__main__":
    os.environ.setdefault("GITCG_RULES", "v7.3.0")
import atexit
import json
from hashlib import sha256
from shutil import copyfile
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import Annotated, Any, Literal
from uuid import uuid4

from gitcg import thread_cleanup, thread_initialize
from mcp.server.fastmcp import FastMCP
from pydantic import Field, StrictInt

from agents.adapters import EXPERT_DECKS
from .strong import DECKS
from teacher.rules import RULES, TERMS
from teacher.view import RULES_HINT, compact, load_cards, messages
from functools import lru_cache

@lru_cache(maxsize=1)
def public_catalog():
    from nextgen.catalog import ASSETS, definitions
    from teacher.build_links import collect_links
    archive = ASSETS / "piovium-7.3.tar.gz"
    cards = load_cards()
    cards.update({str(key): value[0] for key, value in definitions(archive, extended=True).items()})
    return cards, collect_links(cards, archive)
from .match import match

# Pin the completed run so active training cannot change an opponent mid-match.
KAVEH_LAST = Path("runs/v2-kaveh-02/last.pt")
ONLINE05 = Path("runs/v2-online-05/last.pt")
LEGACY_DEFAULT = next((p for p in (KAVEH_LAST, Path("runs/v2-kaveh-01/last.pt"), ONLINE05) if p.is_file()),
                          Path("runs/v2-online-04/last.pt"))


def default_checkpoint():
    from nextgen.opponent import completed
    latest = completed()
    if latest:
        return latest
    from nextgen.publish_multi import RELEASE
    if (RELEASE/"manifest.json").is_file() and (RELEASE/"last.pt").is_file():
        return RELEASE/"last.pt"
    return LEGACY_DEFAULT


DEFAULT_CHECKPOINT = default_checkpoint()


class GameSeat:
    def __init__(self, seat, opponent, decks, seed, checkpoint, output, concise):
        self.game_id = uuid4().hex
        self.seat = seat
        self.concise = concise
        self.requests = Queue()
        self.answers = Queue()
        self.current = None
        self.worker = Thread(target=self.run, args=(opponent, decks, seed, checkpoint, output),
                             daemon=True)

    def decide(self, row, events, flags, meta, cards):
        cards, references = public_catalog()
        view = json.loads(messages(row, events, cards, flags, references=references)[-1]["content"])
        if self.concise:
            for field in ("定义", "关联说明"):
                view[field] = {key: text.split()[0] for key, text in view[field].items()}
            view.pop("术语", None)
        self.requests.put(dict(status="choose", game_id=self.game_id,
                               decision=f"{self.game_id}-{meta['step']}", view=view))
        answer = self.answers.get()
        if answer is None:
            raise RuntimeError("cancelled")
        index, notes = answer
        meta.update(notes)
        return index

    def run(self, opponent, decks, seed, checkpoint, output):
        names = [opponent, opponent]
        names[self.seat] = "agent"
        thread_initialize()
        try:
            folder = output / self.game_id
            with TemporaryDirectory() as tmp:
                game = Path(tmp)/"game"
                if opponent == "transformer":
                    digest = sha256(Path(checkpoint).read_bytes()).hexdigest()
                    report = match(names, decks, seed, game, checkpoint=checkpoint,
                                   controller=self.decide, preview_labels=True, full_policy=True, record_order=True)
                    report["checkpoint_sha256"] = digest
                    rows = [json.loads(line) for line in (game/"decisions.jsonl").read_bytes().splitlines()]
                    folder.mkdir(parents=True)
                    if (game/"preparation.jsonl").exists():
                        copyfile(game/"preparation.jsonl", folder/"preparation.jsonl")
                    for name in ("spectator-private.json", "decisions.jsonl", "board.json"):
                        copyfile(game/name, folder/name)
                else:
                    report, rows = match(names, decks, seed, game, checkpoint=checkpoint,
                                         headless=True, controller=self.decide, preview_labels=True, record_order=True)
                    folder.mkdir(parents=True)
            winner = report["winner"]
            result = "draw" if winner is None else "win" if winner == self.seat else "loss"
            with (folder/"agent.jsonl").open("x", encoding="utf8") as stream:
                for row in rows:
                    if row["provenance"]["seat"] == self.seat:
                        stream.write(compact(row)+"\n")
            # A stable, provider-independent training record.  It deliberately
            # contains only the acting seat's observation and the annotations
            # supplied through play().
            with (folder/"training.jsonl").open("x", encoding="utf8") as stream:
                for row in rows:
                    if row["provenance"]["seat"] != self.seat:
                        continue
                    p = row["provenance"]
                    stream.write(compact({
                        "schema": "piovium-mcp-training-v1",
                        "game_id": self.game_id, "step": p["step"],
                        "seat": self.seat, "round": p.get("round"),
                        "observation": {k:v for k,v in row.items()
                                        if k not in {"provenance", "public_history"}},
                        "action": p.get("chosen"),
                        "reason": p.get("reason", ""),
                        "strategy": p.get("strategy", ""),
                        "round_plan": p.get("round_plan", ""),
                        "action_sequence_plan": p.get("action_sequence_plan", ""),
                    })+"\n")
            (folder/"report.json").write_text(compact(report), "utf8")
            self.requests.put(dict(status="finished", game_id=self.game_id, result=result,
                                   rounds=report["rounds"], steps=report["steps"]))
        except Exception as error:
            self.requests.put(dict(status="failed", game_id=self.game_id, error=type(error).__name__))
        finally:
            thread_cleanup()

    def advance(self):
        try:
            self.current = self.requests.get(timeout=60)
        except Empty:
            self.close()
            self.current = dict(status="failed", game_id=self.game_id, error="timeout")
        return self.current

    def close(self):
        if self.worker.is_alive():
            self.answers.put(None)
            self.worker.join(timeout=5)


def create_server(checkpoint=None, output=Path("runs/mcp")):

    server = FastMCP("Piovium", log_level="WARNING",
                     instructions="先查 rules 和 decks。只控制自己的座位，逐步调用 play，直到 finished。")
    cards, _ = public_catalog()
    cards.setdefault("321043", '伊比尼伯龙之眼 support 6*Aligned 此卡牌进入手牌时：治疗我方受伤最多的角色1点。 我方宣布结束时：如果此牌在手牌中，则随机将其置于我方牌组中。 入场与结束阶段时：赋予我方随机4张手牌费用降低。')
    lock = Lock()
    game = None

    @server.tool()
    def rules() -> dict[str, Any]:
        """查看七圣召唤行动规则、反应、术语和候选列含义。"""
        return dict(rules=RULES_HINT + RULES.replace("只输出动作JSON。", ""), terms=TERMS,
                    usage="候选从0编号。费用为指定元素、同色、任意、能量。来源和目标引用当前实体编号。"
                          "调和元素为生成骰色，实付骰固定。每步核对最新局面、对方结束状态与行动权，再调整计划。"
                          "起手换牌、选出战、重投、强制动作自动处理。")

    @server.tool()
    def decks(name: str | None=None) -> dict[str, Any]:
        """列出预设牌组及角色。传入名称查看构筑和临场变招支持情况，牌表不代表抽取顺序。"""
        if name is not None:
            if name not in DECKS:
                raise ValueError("unknown deck")
            return dict(characters=DECKS[name]["characters"], cards=sorted(DECKS[name]["cards"]),
                        expert=name in EXPERT_DECKS)
        return {name: deck.get("names") or [cards.get(str(key), str(key)).split()[0]
                                             for key in deck["characters"]]
                for name, deck in DECKS.items()}

    @server.tool()
    def definitions(ids: list[StrictInt]) -> dict[str, Any]:
        """按公开定义 ID 查卡牌、角色或技能文字，每次最多 20 个。"""
        if not 1 <= len(ids) <= 20:
            raise ValueError("use 1 to 20 definition IDs")
        return {str(key): cards.get(str(key), "未知") for key in ids}

    @server.tool()
    def start_game(deck: str, opponent: Literal["rule", "dstcg", "expert", "transformer", "openshen"]="rule",
                   opponent_deck: str | None=None, seat: Literal[0, 1]=0,
                   seed: Annotated[int, Field(ge=1, le=2147483647)]=8173,
                   concise: bool=False) -> dict[str, Any]:
        """开始本地对战，返回首次决策。默认镜像，seat 0 为下方。
        每局记录会保存本方可见状态、动作、reason 和三层计划，可用于训练和视频。
        concise 仅列卡名，详情用 definitions 查。"""
        nonlocal game
        rival = opponent_deck or deck
        if deck not in DECKS or rival not in DECKS:
            raise ValueError("unsupported deck")
        if opponent == "expert" and rival not in EXPERT_DECKS:
            raise ValueError("unsupported expert deck, choose opponent_deck from " + ", ".join(k for k in EXPERT_DECKS if k in DECKS))
        chosen_path = checkpoint or default_checkpoint()
        if opponent == "transformer" and not chosen_path.is_file():
            raise ValueError("server needs --checkpoint")
        with lock:
            if game and game.current["status"] == "choose":
                raise ValueError("game active, call state")
            pair = [DECKS[rival], DECKS[rival]]
            pair[seat] = DECKS[deck]
            game = GameSeat(seat, opponent, pair, seed, chosen_path, output, concise)
            game.worker.start()
            return game.advance()

    @server.tool()
    def state() -> dict[str, Any]:
        """重新读取当前玩家可见局势、近期公开事件和候选。不会推进对局。"""
        with lock:
            return game.current if game else dict(status="idle", default_transformer=(checkpoint or default_checkpoint()).parent.name)

    @server.tool()
    def play(decision: str, action: StrictInt, reason: Annotated[str, Field(min_length=1, max_length=120)],
             strategy: str="", round_plan: str="", action_sequence_plan: str="") -> dict[str, Any]:
        """提交当前 decision 的一个候选编号和一句动作目的，可附整局、回合和本次连续行动目标。返回下次决策或终局。"""
        with lock:
            if not game or game.current.get("decision") != decision:
                raise ValueError("stale decision, call state")
            view = game.current["view"]
            moves = next(value for key, value in view.items() if key.startswith("候选["))
            if not 0 <= action < len(moves) or moves[action][0] != action:
                raise ValueError("illegal action")
            notes = dict(reason=reason, strategy=strategy, round_plan=round_plan,
                         action_sequence_plan=action_sequence_plan)
            if not reason.strip() or any(len(text) > 240 for text in notes.values()):
                raise ValueError("use short visible goals")
            game.answers.put((action, notes))
            return game.advance()

    @server.tool()
    def recording(game_id: str) -> dict[str, Any]:
        """获取已结束对局的训练素材文件路径和视频记录说明。只返回本地相对路径。"""
        with lock:
            if not game or game.game_id != game_id:
                raise ValueError("unknown game")
            if game.current.get("status") != "finished":
                raise ValueError("game is not finished")
        folder = output / game_id
        def display(path):
            try:
                return str(path.relative_to(Path.cwd()))
            except ValueError:
                return path.name
        return {"schema": "piovium-mcp-training-v1", "game_id": game_id,
                "training": display(folder/"training.jsonl"),
                "agent_log": display(folder/"agent.jsonl"),
                "report": display(folder/"report.json"),
                "video": "Use agent_log plus report with arena studio/spectator.",
                "privacy": "training.jsonl 与 agent.jsonl 仅记录行动座位视角和训练标签。"
                           "report.json 含双方初始牌序，完整回放可能含双方私有信息，仅用于赛后复盘。"}

    @server.tool()
    def abandon(game_id: str) -> dict[str, Any]:
        """放弃指定的进行中对局，不计入已完成记录。"""
        nonlocal game
        with lock:
            if not game or game.game_id != game_id or game.current["status"] != "choose":
                raise ValueError("no matching active game")
            game.close()
            game = None
            return dict(status="idle")

    @atexit.register
    def shutdown():
        if game:
            game.close()

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/mcp"))
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error("checkpoint missing")
    create_server(args.checkpoint, args.output).run(transport="stdio")
