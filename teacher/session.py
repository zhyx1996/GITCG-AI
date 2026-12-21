"""Reconstructible, seat-local r6 chat history."""
import json
from .view import compact


class Session:
    def __init__(self):
        self.owner = self.round = self.step = None
        self.plans = {}
        self.history = []

    def prepare(self, prompt, meta):
        owner = meta["game"], meta["seat"]
        if self.owner != owner:
            self.owner = owner
            self.plans.clear()
            self.step = None
        if self.round != meta["round"]:
            self.round = meta["round"]
            self.plans.pop("round_plan", None)
            self.plans.pop("action_sequence_plan", None)
            self.step = None
        # Global action indices include both players and non-teacher decisions.
        if self.step != meta["step"] - 1:
            self.history.clear()
            self.start = meta["step"]
        state = json.loads(prompt[-1]["content"])
        state["已有计划"] = self.plans
        if self.history:
            state["上步已执行"] = self.last_move
        current = {"role": "user", "content": compact(state)}
        return [prompt[0], *self.history, current]

    def accept(self, prompt, meta, index):
        reply = dict(action=index, reason=meta["reason"])
        for key in ("strategy", "round_plan", "action_sequence_plan"):
            if key in meta:
                self.plans[key] = reply[key] = meta[key]
        self.step = meta["step"]
        self.history.extend([prompt[-1], {"role": "assistant", "content": compact(reply)}])
        state = json.loads(prompt[-1]["content"])
        move = next(v for k, v in state.items() if k.startswith("候选["))[index]
        self.last_move = dict(action=index, verb=move[1], definition=move[4])
        if len(move) <= 7 or not move[7]:
            self.plans.pop("action_sequence_plan", None)
        return dict(sequence_id=self.start, sequence_step=self.step-self.start, plans=self.plans.copy())
