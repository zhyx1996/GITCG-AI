"""Verify a completed collection without a key, network, optimizer or parameter updates."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json

import torch

from bridge import ELEMENTS, require
from nextgen.catalog import Catalog
from nextgen.features import batch
from nextgen.policy import Policy, losses
from .client import request_body
from .view import VERSION, R6, compact, load_cards, messages
from .session import Session


def verified_rows(directory, *, strict_prompt=True):
    report = json.loads((directory/"report.json").read_bytes())
    require(report["prompt_version"] in (VERSION, R6, "teacher-7.2-r5", "teacher-7.2-r4", "teacher-7.2-r2", "teacher-7.2-r1") and report["mode"] in ("api", "mock"), "version/mode")
    sessions = [Session(), Session()]
    expected = "mock" if report["mode"] == "mock" else "teacher"
    cards = load_cards()
    audit = {}
    for line in (directory/"actions.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        k = event["game"], event["step"]
        require(k not in audit, "duplicate step")
        audit[k] = event
    for g in report["games"]:
        gid = g["game"]
        require(Path(gid).name == gid, "invalid game name")
        if g["status"] != "FINISHED":
            require(g["rows"] == 0, "unfinished game")
            continue
        keys = {(gid, j) for j in range(g["actions"]) if audit[gid, j]["source"] == expected}
        require(len(keys) == g["rows"], "row count")
        if not keys:
            continue
        with (directory/f"{expected}-{gid}.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                m = row["provenance"]
                k = m["game"], m["step"]
                require(k in keys and m["source"] == expected and m["seat"] in g["teacher_seats"], "provenance")
                keys.remove(k)
                require(all(m.get(key) == val for key, val in audit[k].items()), "audit mismatch")
                require(row["imitation_weight"] == float(expected == "teacher"), "weight")
                require(len(row["legal_actions"]) == m["legal"] > 1 and
                        type(row["chosen"]) is int and 0 <= row["chosen"] < m["legal"] and
                        row["chosen"] == m["chosen"], "action label")
                if expected=="teacher" and report["prompt_version"] in ("teacher-7.2-r5", R6):
                    require(m.get("reason_source")=="decision" and 0<len(m.get("reason",""))<=60, "reason")
                chosen = row["legal_actions"][row["chosen"]]
                require(chosen["verb"] == m["verb"], "verb")
                pay = Counter(ELEMENTS[v-1] for v in m["used_dice"])
                require(all(pay[el] == chosen["features"]["payment_"+el] for el in ELEMENTS), "payment")
                require(row["outcome"] == (.5 if g["winner"] is None else float(g["winner"] == m["seat"])),
                        "wrong outcome perspective")
                prompt = messages(row, m["public_history"], cards, m["legend_used"], report["prompt_version"])
                effort = report.get("reasoning_effort")
                if report["prompt_version"] == R6:
                    session = sessions[m["seat"]]
                    prompt = session.prepare(prompt, m)
                    if effort == "adaptive":
                        effort = "low" if "round_plan" in session.plans else "high"
                    saved = session.accept(prompt, m, row["chosen"])
                    require(all(m[key] == value for key, value in saved.items()), "session mismatch")
                require(effort == m.get("requested_effort"), "effort mismatch")
                native_type = m.get("requested_thinking")
                native = native_type is not None
                output = (report.get("plan_output_tokens", report["budget"]["output"])
                          if native_type == "enabled" else report["budget"]["output"])
                body = request_body(report["model"], prompt, output,
                                    report.get("no_thinking", False), effort,
                                    native, native_type or "disabled")
                prompt_match = sha256(compact(body).encode()).hexdigest() == m["prompt_sha256"]
                require(prompt_match or not strict_prompt, "prompt mismatch")
                if not prompt_match:
                    m["audit_hash_verified"] = False
                else:
                    m["audit_hash_verified"] = True
                yield row
        require(not keys, "missing rows")


@torch.no_grad()
def verify(directory):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = Policy().eval()
    catalog = Catalog()
    count, group = 0, []

    def check(rows):
        inputs = batch(rows, catalog)
        output = model(**inputs)
        logits, value, aux = output
        require(all(torch.isfinite(v) for v in losses(output, rows).values()), "nonfinite losses")
        require(torch.isfinite(logits[inputs["act_keep"]]).all() and torch.isfinite(value).all()
                and torch.isfinite(aux).all(), "nonfinite output")
        require(torch.isneginf(logits[~inputs["act_keep"]]).all(), "padding")
    for row in verified_rows(directory):
        group.append(row)
        count += 1
        if len(group) == 16:
            check(group)
            group = []
    if group:
        check(group)
    return dict(verified_rows=count, missing_definitions=sorted(catalog.missing), optimizer_steps=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(verify(p.parse_args().directory)))
