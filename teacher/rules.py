"""7.2 action reference; only expand definitions mentioned by visible objects."""
import json
from pathlib import Path
from functools import lru_cache

RULES = """
回合与资源：双方通常各投8骰。普通攻击、元素战技通常各充能1；爆发按费用消耗充能。切人通常花1任意骰。战斗行动交替进行，快速行动后可继续，若对方已结束则本方可连续行动。先结束者先结算本方结束阶段效果、下轮先动。通常各抽2张；手牌上限10，召唤区和支援区各4。被击倒后换出战不等于普通切换行动。
符号：cryo冰 hydro水 pyro火 electro雷 anemo风 geo岩 dendro草 omni万能。Void是任意骰，Same是同色，Energy是充能。fast为真表示快速行动。以候选实付和特殊卡面为准。
附着：冰水火雷草能附着，风岩不留附着。反应消耗相应附着；冰草共存时先反应冰并保留草。纯附着触发反应不造成伤害。以下加值只加在触发反应的那次伤害，非倍率。
冰火融化、水火蒸发均+2。火雷超载+2，若目标出战则强制切至下一个角色。
冰雷超导、水雷感电均+1，并对目标方其余角色各造成1穿透。冰水冻结+1，目标本回合无法使用技能；后续火或物理伤害解除冻结且该伤害+2。
风打冰水火雷触发扩散，主目标不加伤，对其余敌角各造成1对应元素伤害，可继续反应。岩打这四元素触发结晶，+1，己方出战获得1点护盾，结晶护盾最多2点。
草火燃烧+1，召唤燃烧烈焰，结束阶段1火，1次可叠至2。草水绽放+1，生成草原核，后续对敌出战的火或雷伤+2一次。草雷激化+1，生成激化领域，后续对敌出战的草或雷伤+1共两次。
关联说明只解释可能生成的效果，不表示已经生效。场上已有实体按其定义和当前剩余量判断。同名不同定义不叠算。只输出动作JSON。"""

TERMS = {
    "穿透":"穿透伤害不享受加伤，也不被护盾抵消。",
    "重击":"行动前本方骰子总数为偶数时，普通攻击视为重击。",
    "下落攻击":"本回合切换出战后，下一个战斗行动若为普通攻击，视为下落攻击；中间快速行动不打断。",
    "特技":"特技不视为使用角色技能，不能据此触发使用技能后效果。",
    "持续回合":"结束阶段递减，归零移除。",
    "可用次数":"通常触发一次消耗一次，用尽移除；每回合次数限制则在新回合刷新。",
    "饱腹":"本回合不能再食用料理。",
    "料理":"角色吃料理后通常本回合饱腹。",
    "秘传":"每局每方至多打出一张秘传。",
    "附魔":"通常把物理伤害转成指定元素伤害，可触发反应。",
    "月感电":"仅有对应替换效果时，感电改为月感电，不加伤也不穿透，改为召唤雷暴云。",
    "月绽放":"仅有对应替换效果时，绽放改为月绽放，+1，随机一张非零费己方手牌获费用降低，不生成草原核。",
    "月结晶":"仅有对应替换效果时，水结晶改为月结晶，+1，生成月笼协奏手牌，不生成结晶盾。",
    "护盾":"抵消可被抵挡的伤害，通常每抵消1点消耗1点盾。",
    "准备技能":"通常到下次行动自动使用准备的技能，切走可能中断准备。"
}

@lru_cache(maxsize=1)
def links():
    return json.loads(Path(__file__).with_name("links.json").read_bytes())

def enrich(content,cards, references=None):
    kinds,refs=references if references is not None else links()
    visible=content["定义"]
    skills={k for k in visible if k in kinds}
    for k,v in visible.items():
        if " character " in v:
            skills.update(i for i in refs.get(k,[]) if i in kinds)
    content["技能类别"]={i:cards[i].split()[0]+"/"+kinds[i] for i in sorted(skills)}
    related={}
    for k in sorted(set(visible)|skills):
        for i in refs.get(k,[]):
            v=cards[i]
            parts=v.split()
            if i not in visible and len(parts)>2 and parts[1] in {"status","combatStatus","summon","eventCard"} and parts[0] in cards[k]:
                related[i]=v
    for ordinary,enhanced,talent in [("112021","112023","212021"),("113031","113032","213031")]:
        if ordinary in related or enhanced in related:
            for i,condition in [(ordinary,"未装备天赋时生成"),(enhanced,"装备"+cards[talent].split()[0]+"时生成")]:
                if i in related:
                    related[i]+="（"+condition+"）"
    text=" ".join([*visible.values(),*related.values()])
    for word,keys in [("月感电",["205"]),("月结晶",["211","212"]),("生命之契",["122"])]:
        if word in text:
            related.update({k:cards[k] for k in keys if k not in visible})
    content["关联说明"]=related
    content["术语"]=[v for k,v in TERMS.items() if k in text or k=="穿透"]
