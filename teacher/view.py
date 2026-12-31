"""Only an acting player's relative, whitelisted view crosses the model boundary."""
from hashlib import sha256
import json
from pathlib import Path

from nextgen.history import public_events
from bridge import ELEMENTS, require

CARDS = Path(__file__).with_name("cards.json")
VERSION = "teacher-7.2-r3"
R6 = "teacher-7.2-r6"
SYSTEM = """你是七圣召唤7.2行动玩家，目标是整局获胜。只按给出的当前视角和合法动作选择一步。
考虑斩杀、元素反应、站位、资源、抢先手与后续回合。对手手牌内容和骰色未知。历史只列最近公开事件，可能不完整。
实体编号仅本步有效。字典按卡牌/角色/技能定义编号查询。切人目标或技能主伤害目标见目标列。
费用依次为指定元素数、同色数、任意数、能量数。调和的元素为生成骰色。实付骰不可更改，快速行动通常不交出行动权。
只返回一个 JSON 对象 {"action":整数}，整数必须来自候选的编号列，从0开始。不要解释，不要返回定义编号。"""


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_cards():
    import torch
    from nextgen.catalog import ASSETS, CACHE, definitions
    entries = definitions(ASSETS / "piovium.tar.gz")
    hashes = torch.load(CACHE, weights_only=True, map_location="cpu")["text_hashes"]
    cards = {k: v[0] for k, v in entries.items()}
    require({k: sha256(t.encode()).hexdigest() for k, t in cards.items()} == hashes,
            "teacher text differs from student cache")
    CARDS.write_text(compact(cards), encoding="utf8")


def load_cards():
    return json.loads(CARDS.read_bytes())


def dice(features, prefix):
    return {el: features[prefix+el] for el in ELEMENTS if features.get(prefix+el)}


RULES_HINT = """
基本规则：击倒对方全部角色获胜。通常每轮重投后用本轮骰子行动，未用骰通常不保留。技能和普通切人通常让出行动权。先宣布结束者下轮先动，本轮对方能继续行动直到也结束。结束阶段还会结算召唤物等效果。
元素调和会消耗手牌来换骰色，不增加骰数。使用爆发还需能量。检查当前附着和反应、护盾、召唤物与双方剩余资源。以卡面特殊效果和合法候选为准。"""


def messages(row, events, cards, legend_used, version=VERSION, *, references=None):
    used, board, teams, refs = set(), [], {}, {}
    for i, e in enumerate(row["entities"], 1):
        f, side, kind = e["features"], e["side"], e["kind"]
        if kind == "team":
            view = {"手牌数": f["hand_count"], "牌库数": f["deck_count"],
                    "骰数": f["dice_count"], "已用秘传": legend_used[side]}
            if side == "self":
                view["骰子"] = dice(f, "dice_")
            teams[side] = view
            continue
        require(kind in {"hand_card", "character", "support", "summon", "status", "equipment"}
                and not (kind == "hand_card" and side != "self"), "private or unknown entity")
        key = e["card_id"]
        used.add(key)
        refs[e["ref"]] = i
        info = {k: f[k] for k in ("slot", "hp", "max_hp", "energy", "max_energy", "uses", "cost") if k in f}
        detail = row.get("card_details", {}).get(e["ref"], {})
        if detail.get("per_round"):
            info["本回合尚有触发次数"] = True
        if detail.get("mods"):
            info["附件"] = detail["mods"]
        if kind == "hand_card":
            mods = row.get("own_modifiers", [])
            slot = f.get("slot", -1)
            attachments = mods[slot] if 0 <= slot < len(mods) else detail.get("mods", [])
            for mod in attachments:
                label = {201: "增费", 202: "减费", 204: "电击层数", 206: "赋能", 207: "不可调和", 208: "效果无效"}.get(mod["id"])
                if label and mod.get("count", 1):
                    info[label] = info.get(label, 0) + mod.get("count", 1) if mod["id"] in (201, 202, 204) else True
        if f.get("active"):
            info["出战"] = True
        if f.get("aura_count"):
            info["附着"] = [el for el in ELEMENTS if f.get("aura_"+el)]
        board.append([i, side, kind, key, info])
    options = []
    for j, a in enumerate(row["legal_actions"]):
        f = a["features"]
        key = int(a["action_id"].split("/")[-1]) if a.get("action_id") else None
        if key:
            used.add(key)
        targets = ([a["target"]] if a.get("target") else []) + a.get("extra_targets", [])
        options.append([j, a["verb"], refs[a["source"]] if a.get("source") else None,
                        [refs[t] for t in targets], key, a.get("element"),
                        [f[k] for k in ("elemental_cost", "same_cost", "any_cost", "energy_cost")],
                        f["fast"], dice(f, "payment_")])
    used.update(item[3] for item in events if item[3])
    content = {"回合": row["global"]["round"], "对方已结束": row["global"]["opp_ended_round"],
               "队伍": teams, "实体[编号,方,类型,定义,属性]": board,
               "资源[归属实体,名称,值]": [[refs[x["owner"]], x["name"], x["value"]] for x in row["resources"]],
               "近期公开事件[回合,方,事件,定义]": list(events),
               "定义": {str(k): cards.get(str(k), "未知") for k in sorted(used)},
               "候选[编号,动作,来源,目标,定义,元素,费用,快速,实付骰]": options}
    system = SYSTEM if version == "teacher-7.2-r1" else SYSTEM + RULES_HINT
    if version in (VERSION, "teacher-7.2-r4", "teacher-7.2-r5", R6):
        from .rules import enrich, RULES
        enrich(content, cards, references)
        if version in ("teacher-7.2-r4", "teacher-7.2-r5", R6):
            from .cache_study import stable_prompt
            prompt = stable_prompt(content)
            if version in ("teacher-7.2-r5", R6):
                text = prompt[0]["content"].replace(SYSTEM, SYSTEM.rsplit("\n",1)[0]).replace("只输出动作JSON。","")
                if version == R6:
                    prompt[0]["content"] = text.replace("抢先手", "控制行动节奏与先后手") + """
先规划本回合路线，留意部署顺序、角色取舍、对方可能行动和后手展开的价值。先手并非总有利。每次输出或沿用计划前，重新核对当前角色血量、附着、召唤物、骰子、手牌、行动权和对方已结束状态，若局面变化就改写计划。本回合指双方都结束后到下一轮投骰前的完整周期。本次行动指当前玩家连续进行的一组快速行动，对手通常无法插入操作。发生战斗行动、交出行动权、角色阵亡或局面显著变化时，重新规划本次行动。
最新局势已包含此前行动的结算。只选最新候选中的一步。只返回 JSON：
{"action":整数,"reason":"一句中文目的，限60字","strategy":"整局战略","round_plan":"本回合计划","action_sequence_plan":"本次行动计划"}
整局战略限100字，本回合计划限100字，本次行动计划限100字，均为单行。缺失时补齐，沿用时可省略。只写目标，不写推理过程。"""
                    return prompt
                prompt[0]["content"] = text + '\n只返回 {"action":整数,"reason":"一句简短中文目的"}。action用候选编号，reason限60字，只说明该动作希望带来的可见战术收益或取舍，不要推理过程，不假设对手暗牌。'
            return prompt
        system += RULES
    return [{"role": "system", "content": system}, {"role": "user", "content": compact(content)}]


if __name__ == "__main__":
    build_cards()
