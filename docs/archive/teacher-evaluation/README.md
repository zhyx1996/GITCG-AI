# 教师对局评测

25 组牌组各交换一次座位。教师仅负责行动阶段有多个合法候选的选择。换牌、重投、初始出战及其他回调沿用规则策略。对照使用相同牌组，双方由规则策略控制，每组 10 局。

| 路由组 | 提示词 | 教师胜场 | 对照同侧胜场 |
|---|---|---:|---:|
| A | 基本规则 r2 | 5/10 | 30/50 |
| B | 基本规则 r2 | 13/14 | 31/70 |
| B | 反应与术语 r3 | 23/26 | 81/130 |
| 合计 | 混合 | 41/50 | 142/250 |

对照另有 4 局无胜者，按每局半分计算得分率为 57.6%。A 使用 Flash，B 为混合路由，不能把两批差异单独归因于模型或提示词。未完成和有代打的对局不计。状态定义 112136、122034 缺少说明，分别涉及 117、54 个决策。

[局级记录](games.json) 对应 [1,885 条选择](decisions.jsonl)。game 是重编号，seat 是教师座位，winner 是获胜座位。deck_ids 按座位顺序对应 [牌组池](../../../data/arena/decks.jsonl)。step 和 action 从 0 开始，分别表示行动步骤和该步合法候选下标。move 是选中的动作。purpose 是根据行动时局部可见信息事后生成的可能目的，可能有误，不代表模型当时的思考，也不宜直接作为监督标签。

[缓存对比](cache-study.json) 按相邻同座位请求的序列化字符统计。固定前缀、完整快照的相同前缀占比约 51%，整局增量会话累计输入约为 r3 的 11.3 倍。统计没有包含推理内容，也不代表服务商实际缓存命中率。

## 逐局阅读

|组|第一局|换边局|
|---|---|---|
|1|[G01 · 胜](reviews/G01.md)|[G02 · 胜](reviews/G02.md)|
|2|[G03 · 负](reviews/G03.md)|[G04 · 负](reviews/G04.md)|
|3|[G05 · 胜](reviews/G05.md)|[G06 · 胜](reviews/G06.md)|
|4|[G07 · 负](reviews/G07.md)|[G08 · 胜](reviews/G08.md)|
|5|[G09 · 负](reviews/G09.md)|[G10 · 负](reviews/G10.md)|
|6|[G11 · 胜](reviews/G11.md)|[G12 · 胜](reviews/G12.md)|
|7|[G13 · 胜](reviews/G13.md)|[G14 · 胜](reviews/G14.md)|
|8|[G15 · 负](reviews/G15.md)|[G16 · 胜](reviews/G16.md)|
|9|[G17 · 胜](reviews/G17.md)|[G18 · 胜](reviews/G18.md)|
|10|[G19 · 胜](reviews/G19.md)|[G20 · 胜](reviews/G20.md)|
|11|[G21 · 胜](reviews/G21.md)|[G22 · 胜](reviews/G22.md)|
|12|[G23 · 胜](reviews/G23.md)|[G24 · 胜](reviews/G24.md)|
|13|[G25 · 胜](reviews/G25.md)|[G26 · 胜](reviews/G26.md)|
|14|[G27 · 胜](reviews/G27.md)|[G28 · 胜](reviews/G28.md)|
|15|[G29 · 胜](reviews/G29.md)|[G30 · 胜](reviews/G30.md)|
|16|[G31 · 胜](reviews/G31.md)|[G32 · 负](reviews/G32.md)|
|17|[G33 · 胜](reviews/G33.md)|[G34 · 胜](reviews/G34.md)|
|18|[G35 · 胜](reviews/G35.md)|[G36 · 胜](reviews/G36.md)|
|19|[G37 · 胜](reviews/G37.md)|[G38 · 胜](reviews/G38.md)|
|20|[G39 · 胜](reviews/G39.md)|[G40 · 胜](reviews/G40.md)|
|21|[G41 · 胜](reviews/G41.md)|[G42 · 胜](reviews/G42.md)|
|22|[G43 · 胜](reviews/G43.md)|[G44 · 胜](reviews/G44.md)|
|23|[G45 · 胜](reviews/G45.md)|[G46 · 胜](reviews/G46.md)|
|24|[G47 · 胜](reviews/G47.md)|[G48 · 胜](reviews/G48.md)|
|25|[G49 · 负](reviews/G49.md)|[G50 · 负](reviews/G50.md)|
