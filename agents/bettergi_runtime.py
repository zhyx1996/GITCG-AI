"""Runtime adapter for text-only BetterGI TCG strategies."""
from dataclasses import dataclass
from .bettergi_catalog import BetterGIStrategy, load_strategies
from .adapters import desc, key, EL
from teacher.rules import links

ALIASES = {
    "雷神": "雷电将军", "皇女": "菲谢尔", "科莱": "柯莱", "鲸鱼": "吞星之鲸", "丘丘王": "丘丘岩盔王",
}
CHARACTER_IDS = {
    "迪希雅": 1309, "八重神子": 1408, "纯水精灵": 2201, "白术": 1705,
    "菲谢尔": 1401, "林尼": 1310, "芙宁娜": 1211, "卡维": 1708,
    "吞星之鲸": 2204, "刻晴": 1403, "雷电将军": 1407, "甘雨": 1101,
    "阿贝多": 1604, "莫娜": 1203, "砂糖": 1501, "琴": 1502,
    "重云": 1104, "申鹤": 1107, "柯莱": 1701, "科莱": 1701, "丘丘岩盔王": 2601,
}

@dataclass
class BetterGIStrategyBot:
    strategy: BetterGIStrategy
    position: int = 0

    @property
    def deck_characters(self):
        return tuple(CHARACTER_IDS.get(ALIASES.get(name, name)) for name in self.strategy.characters)

    def choose(self, row):
        active = next((c for c in row.get("entities", []) if c.get("side") == "self" and c.get("kind") == "character" and c.get("features", {}).get("active")), None)
        active_name = desc(active["card_id"]).split()[0] if active else ""
        active_name = ALIASES.get(active_name, active_name)
        moves = row["legal_actions"]
        for index in range(self.position, len(self.strategy.moves)):
            planned = self.strategy.moves[index]
            wanted = ALIASES.get(planned.character, planned.character)
            if wanted != active_name:
                # The text format names the character that should act next.
                # Switch to that character before consuming the planned skill.
                from .adapters import board
                state = board(row)
                for i, action in enumerate(moves):
                    if action.get("verb") != "switch" or not action.get("target"):
                        continue
                    slot = int(action["target"].split("/")[-1])
                    if slot >= len(state["characters"]):
                        continue
                    name = desc(state["characters"][slot]["id"]).split()[0]
                    if ALIASES.get(name, name) == wanted:
                        return i, f"bettergi/{self.strategy.name}/切人/{planned.character}"
                return self._end(moves)
            # BetterGI numbers the skill buttons from right to left:
            # 1 = Elemental Burst, 2 = Elemental Skill, 3 = Normal Attack.
            # Some characters such as Ganyu also use skill 4 for Normal Attack.
            wanted_skill = {
                1: "元素爆发",
                2: "元素战技",
                3: "普通攻击",
                4: "普通攻击",
            }[planned.skill]
            for i, action in enumerate(moves):
                if action.get("verb") != "use_skill":
                    continue
                skill_name = links()[0].get(str(key(action)))
                if skill_name == wanted_skill:
                    self.position = index + 1
                    return i, f"bettergi/{self.strategy.name}/技能{planned.skill}"
            # The native BetterGI task burns an arbitrary hand card to tune
            # one die toward the active character's element. It does not
            # replace the planned skill with another skill.
            if planned.skill == 1 and active:
                energy = active.get("features", {}).get("energy", 0)
                if energy < active.get("features", {}).get("max_energy", energy):
                    return self._end(moves)
            active_element = next((a.get("element") for a in moves if a.get("verb") == "use_skill"), None)
            if not active_element and active:
                active_element = EL[(int(active["card_id"]) // 100) % 10 - 1]
            if active_element:
                for i, action in enumerate(moves):
                    if action.get("verb") == "tune" and action.get("element") == active_element:
                        return i, f"bettergi/{self.strategy.name}/烧牌调和"
            return self._end(moves)
        return self._end(moves)

    def _end(self, moves):
        for i, action in enumerate(moves):
            if action.get("verb") == "end_round":
                return i, f"bettergi/{self.strategy.name}/结束回合"
        from teacher.collect import rule
        return rule(moves), f"bettergi/{self.strategy.name}/fallback"

def strategy_names():
    return tuple(load_strategies())
