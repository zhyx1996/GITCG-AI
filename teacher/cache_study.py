"""Offline prefix study. No provider calls and no cross-seat chat history."""
import json
from pathlib import Path
from .view import SYSTEM, compact, messages, load_cards
from .rules import RULES, TERMS
ROOT = Path("runs/teacher/evaluation")

REFERENCE = """标准对局，不采用自行巧局规则。目标是击倒全部敌角。开局各抓5张，可一次换任意张，然后各选出战。每轮投掷、行动、结束。通常有一次任选骰重投机会。
同色费用可用万能补齐。调和弃一手牌，把一骰转为己方出战元素，不增加骰数。手牌通常快速，标明战斗行动的牌通常交出行动权。双方都结束后才结算结束阶段。先宣布结束者成为下轮先手。通常本轮余骰不留到下轮。
同一时点先当前方后对方，各方依次处理角色、装备和角色状态、出战状态、召唤物、支援，同类按入场次序。生命归零在效果结算后判击倒，清除装备、角色状态和充能；免于击倒时保留。标准规则进入第15回合仍未分胜负双方均未获胜。\n\n决策提示：先理解整回合目标，再选择当前一步。抢先与让先都可能正确，依据爆发窗口、保护核心、诱导对手结束、送掉低价值角色和下轮先手价值判断。快速行动可以在不交出行动权时穿插，部署伙伴、支援、装备和料理要考虑本回合剩余次数与后续战斗行动。对方隐藏手牌、隐藏骰子和牌库顺序不可推断。每次计划沿用前，重新核对血量、附着、召唤物、骰子、手牌、行动权和对方是否结束回合，局面改变就调整计划。\n动作理由只说明目的或取舍，不编造不可见信息。
冻结等禁用技能时也无法使用特技。秘传通常在起手中。卡面例外和当前合法候选优先。
"""
PREFIX = SYSTEM+"\n"+REFERENCE+RULES+"\n"+"".join(TERMS.values())


def stable_prompt(content):
    # Reset on every request. Only move currently visible public definitions.
    obj = dict(content)
    defs = obj.pop("定义")
    obj.pop("术语")
    obj.pop("关联说明")
    obj.pop("技能类别")
    public = {k:v for k,v in defs.items() if " character " in v}
    ordered = {"当前角色说明":public,"技能类别":content["技能类别"],
               "关联说明":content["关联说明"],"其余定义":{k:v for k,v in defs.items() if k not in public}, **obj}
    return [{"role":"system","content":PREFIX},{"role":"user","content":compact(ordered)}]


def update(prev, curr):
    if type(prev) is dict and type(curr) is dict:
        return {"移除":[k for k in prev if k not in curr],
                "替换":{k:v for k,v in curr.items() if prev.get(k)!=v or k not in prev}}


def measure():
    from os.path import commonprefix
    cards=load_cards()
    totals={k:dict(chars=0,shared=0,peak=0) for k in ("r3","fixed","session","round")}
    count=games=0
    for marker in sorted(ROOT.glob("*/accepted")):
        for path in sorted((marker.parent/marker.read_text()).glob("teacher-*.jsonl")):
            prev=None
            chats={}
            last={}
            games+=1
            for line in path.read_bytes().splitlines():
                row=json.loads(line)
                m=row["provenance"]
                prompt=messages(row,m["public_history"],cards,m["legend_used"],"teacher-7.2-r3")
                content=json.loads(prompt[1]["content"])
                fixed=stable_prompt(content)
                obj=json.loads(fixed[1]["content"])
                cases={"r3":prompt,"fixed":fixed}
                for name in ("session","round"):
                    if prev is None or (name=="round" and prev["回合"]!=obj["回合"]):
                        chats[name]=[dict(fixed[0],content=PREFIX+"后续替换和移除针对顶层字段，数组整体替换。"),fixed[1]]
                    else:
                        delta=update(prev,obj)
                        restored={k:v for k,v in prev.items() if k not in delta["移除"]}
                        restored.update(delta["替换"])
                        assert restored==obj
                        chats[name].append({"role":"user","content":compact(delta)})
                    cases[name]=chats[name]
                for name,case in cases.items():
                    s=compact(case)
                    t=totals[name]
                    t["chars"]+=len(s)
                    t["shared"]+=len(commonprefix([last.get(name,""),s]))
                    t["peak"]=max(t["peak"],len(s))
                    last[name]=s
                for chat in chats.values():
                    chat.append({"role":"assistant","content":compact({"action":row["chosen"]})})
                prev=obj
                count+=1
    result=dict(games=games,steps=count,unit="serialized Unicode characters, adjacent same-seat prompts, no reasoning",cases=totals)
    print(result)
    (ROOT/"cache-study.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    measure()
