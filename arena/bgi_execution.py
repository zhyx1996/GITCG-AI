"""Single-match BetterGI executor. Only publishes typed, local player actions."""
import time
from uuid import uuid4


def slot(entity, kind, side="self"):
    if entity["kind"] != kind or entity["side"] != side:
        raise ValueError("目标区域不匹配")
    return entity["features"]["slot"]


def describe(row, action, board):
    meta = row["_capture_meta"]
    phase = meta["protocol_phase"]
    if meta.get("skipped_numbers") or set(meta["warnings"])-{"dice_opponent_count_only"}:
        return None
    participants = getattr(board,"allowed_controllers",[])
    if participants and board.raw["viewer"] not in participants:
        return None
    own = [e for e in row["entities"] if e["side"]=="self"]
    ent = {e["ref"]:e for e in row["entities"]}
    chars = [e for e in own if e["kind"]=="character" and e["features"]["alive"]]
    if not chars:
        return None
    if phase in ("draw","switch_hands") and meta["round"] in (0,1):
        if ent["self"]["features"]["hand_count"]==5:
            return dict(verb="mulligan", slots=[])
    if phase in ("dice","reroll_dice"):
        if ent["self"]["features"]["dice_count"]:
            return dict(verb="roll", slots=[])
    if phase in ("select_card","discover") and row["global"].get("own_turn"):
        # Only select a known displayed blessing. Never infer an ordered list from hidden data.
        if {e.get("card_id") for e in chars} >= {1708,1203}:
            return dict(verb="choice")
    if meta.get("active_choices"):
        # Prefer Mona for the five-legend opener, otherwise a surviving high-HP unit.
        choices = [e for e in chars if e["ref"] in meta["active_choices"]]
        if not choices:
            return None
        pick = max(choices,key=lambda e:(phase=="choose_active" and e.get("card_id")==1203,e["features"]["hp"]))
        return dict(verb=row["phase"],slot=slot(pick,"character"))
    if phase!="action" or not row["global"]["own_turn"] or not action:
        return None
    verb=action["verb"]
    result=dict(verb=verb, payment={k[8:]:v for k,v in action.get("features",{}).items()
                                   if k.startswith("payment_") and k!="payment_count" and v})
    if verb=="end_round":
        return result
    if verb=="switch":
        result["slot"]=slot(ent[action["target"]],"character")
    elif verb=="use_skill":
        skill=int(action["action_id"].split("/")[1])
        skills=meta.get("buttons",[])
        if skill not in skills or len(skills) not in (3,4) or action.get("extra_targets"):
            return None
        result.update(skill=skill,button=4-len(skills)+skills.index(skill))
    elif verb in ("play_card","tune"):
        card=ent[action["source"]]
        index=slot(card,"hand_card")
        field=board.fields[board.raw["viewer"]]
        hand=field["hand_zone"]["card_list"]
        if not 0<=index<len(hand)<=10 or board.cards[hand[index]]["id"]!=card["card_id"]:
            return None
        targets=[]
        for ref in ([action["target"]] if action.get("target") else [])+action.get("extra_targets",[]):
            target=ent[ref]
            if target["kind"] not in ("character","support","summon"):
                return None
            targets.append(dict(kind=target["kind"],side=target["side"],slot=target["features"]["slot"]))
        result.update(slot=index,count=len(hand),card=card["card_id"],targets=targets)
    else:
        return None
    return result


class Execution:
    def __init__(self):
        self.board=None
        self.pending=None
        self.offer=None
        self.blocked=False
        self.stopped=False
        self.confirmed=None

    def reset(self,board):
        if self.board is not None:
            self.stopped=True
        self.board=board
        self.offer=None

    def observe(self,state):
        self.offer=None
        if state.get("skipped_numbers") or set(state.get("warnings",()))-{"dice_opponent_count_only"}:
            self.blocked=True
            if self.pending:
                self.stopped=True
        else:
            self.blocked=False
        if state["winner"] is not None:
            self.stopped=True
        if not self.pending or self.stopped:
            return
        cmd,field_card,history=self.pending
        board=self.board
        viewer=board.raw["viewer"]
        field=board.fields[viewer]
        events=[e for e in board.action_history[history:] if e.get("controller_id")==viewer]
        verb=cmd["verb"]
        if verb=="choice":
            done=state["visible"]["phase"] not in ("select_card","discover")
        elif verb in ("roll","mulligan"):
            done=state["visible"]["phase"] not in (("dice","reroll_dice") if verb=="roll" else ("draw","switch_hands"))
        elif verb in ("switch","choose_active","forced_switch"):
            done=field.get("on_stage_character_guid")==field_card
        elif verb=="use_skill":
            done=any(e["type"]=="use_skill_end" and e.get("skill_id")==cmd["skill"] for e in events)
        elif verb=="end_round":
            done=any(e["type"]=="pass" for e in events)
        else:
            done=field_card not in field["hand_zone"]["card_list"]
        if done:
            self.confirmed=cmd["id"]
            self.pending=None

    def publish(self,row,action):
        if self.pending or self.stopped or self.blocked:
            return
        cmd=describe(row,action,self.board)
        if cmd:
            meta=row["_capture_meta"]
            self.offer=dict(cmd,id=uuid4().hex,seq=meta["seq"],round=meta["round"],
                            phase=meta["protocol_phase"])
            self.created=time.monotonic()

    def claim(self,key):
        cmd=self.current()
        if not cmd or cmd["id"]!=key or cmd["seq"]!=self.board.seq:
            return False
        b=self.board
        field=b.fields[b.raw["viewer"]]
        card=None
        if "slot" in cmd:
            zone="hand_zone" if "card" in cmd else "character_zone"
            card=field[zone]["card_list"][cmd["slot"]]
        self.pending=(cmd,card,len(b.action_history))
        self.offer=None
        return True

    def current(self):
        if self.offer and not self.stopped and time.monotonic()-self.created<18:
            return self.offer
