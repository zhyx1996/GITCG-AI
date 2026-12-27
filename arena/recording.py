"""Local opt-out archives of visible frames and uniquely matched player decisions."""
import json
from pathlib import Path
from uuid import uuid4

RUN = Path(__file__).resolve().parents[1]/"runs"
DISABLED = RUN/"recording.disabled"


def enabled():
    return not DISABLED.exists()


def configure(save):
    RUN.mkdir(exist_ok=True)
    if save:
        DISABLED.unlink(missing_ok=True)
    else:
        DISABLED.touch()


def append(path, item):
    with path.open("a",encoding="utf8") as stream:
        print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=stream)


class GameArchive:
    def __init__(self, rules, automated=False, root=None):
        self.rules = rules
        self.root = root or RUN/"game-records"
        self.mode = "bettergi-enabled" if automated else "advice"
        self.folder = self.previous = None
        self.error = None

    def before(self, board, event):
        from .gcg_action_audit import VERBS, match_action
        from .gcg_candidates import model_row
        from .gcg_service import sequence_evidence
        from .gcg_review import problems
        if "duel" in event:
            self.previous = self.folder = self.error = None
            self.samples = []
            self.frames = self.attempts = 0
            if enabled():
                self.folder = self.root/uuid4().hex
                self.folder.mkdir(parents=True)
            return
        if not self.folder or not self.previous or event["server_seq"] <= board.seq:
            return
        packs = [p for p in event["msg_pack_list"] if p.get("controller_id")==board.raw["viewer"]
                 and p.get("action_type") in VERBS]
        self.attempts += len(packs)
        if len(packs)!=1 or sequence_evidence(event,board.seq)["unresolved"]:
            return
        row = model_row(board,self.previous,self.rules)
        meta = row["_capture_meta"]
        if (row["phase"]!="action" or not row["global"].get("own_turn") or meta["skipped_numbers"]
            or set(meta["warnings"])-{"dice_opponent_count_only"} or any(problems(self.previous["visible"]))):
            return
        hit = match_action(board,row,packs[0])
        if hit["matches"]!=1 or hit["payment_match"] is False:
            return
        idx = hit["index"]
        action = row["legal_actions"][idx]
        if len(row["legal_actions"])<2 or action.get("extra_targets"):
            return
        if action["verb"]=="play_card" and action.get("target") and not hit["expected"].get("target"):
            return
        row.update(chosen=idx,provenance=dict(game=self.folder.name,source="decoded-player",
                   mode=self.mode,step=board.seq,round=meta["round"],verb=action["verb"],
                   paid=hit["paid"],method="unique-match",seat=0))
        self.samples.append(row)

    def after(self, state):
        if not self.folder or not state:
            return
        self.previous = state
        append(self.folder/"frames.jsonl",{k:state[k] for k in ("seq","visible","warnings","skipped_numbers")})
        self.frames += 1
        winner = state["winner"]
        if winner is None:
            return
        result = int(winner==state["viewer"]) if winner in (1,2) else None
        clean = result is not None and not state["skipped_numbers"] and not (
            set(state["warnings"])-{"dice_opponent_count_only"})
        if clean:
            for row in self.samples:
                append(self.folder/"decisions.jsonl",dict(row,outcome=float(result)))
        report = dict(game_id=self.folder.name,source="decoded-player",mode=self.mode,
                      frames=self.frames,attempts=self.attempts,matched=len(self.samples),
                      samples=len(self.samples) if clean else 0,result=result,
                      rounds=state["visible"]["state"]["round"],rules="v7.3.0")
        tmp = self.folder/"report.tmp"
        tmp.write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
        tmp.replace(self.folder/"report.json")
        self.folder = self.previous = None

    def record(self, method, *args):
        try:
            getattr(self,method)(*args)
        except Exception as exc:
            self.folder = self.previous = None
            self.error = type(exc).__name__
            print("记录中断",self.error,flush=True)


def training_rows(root=RUN):
    """Only completed games, viewer moves, no scripted/AI opponent demonstrations."""
    for kind in ("human","game-records"):
        for report in sorted((root/kind).glob("*/report.json")):
            meta = json.loads(report.read_bytes())
            if meta.get("rules")!="v7.3.0":
                continue
            if kind=="game-records" and (not meta.get("samples") or meta.get("mode")!="advice"):
                continue
            path = report.parent/"decisions.jsonl"
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    p = row["provenance"]
                    if kind=="human" and (p.get("seat")!=meta.get("human_seat",0) or p.get("agent")!="human"):
                        continue
                    if row.get("phase")!="action" or len(row["legal_actions"])<2:
                        continue
                    if not 0<=row["chosen"]<len(row["legal_actions"]):
                        raise ValueError("invalid action index")
                    yield row


if __name__=="__main__":
    target = RUN/"training-material"/("local-"+uuid4().hex+".jsonl")
    target.parent.mkdir(parents=True,exist_ok=True)
    count = 0
    with target.open("x",encoding="utf8") as out:
        for row in training_rows():
            print(json.dumps(row,ensure_ascii=False),file=out)
            count += 1
    print(target,count)
