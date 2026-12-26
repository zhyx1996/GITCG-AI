# 从已解码的玩家视角消息生成 V2 输入

在仓库根目录执行，使用项目 Python 和 Node.js 24。

```powershell
npm ci --prefix arena/piovium --ignore-scripts
python -m arena.gcg_candidates snapshots.jsonl
python -m arena.gcg_candidates snapshots.jsonl runs/model/last.pt
python -m arena.gcg_action_audit snapshots.jsonl
```

输入首行是 GCGAskDuelRsp 或 gcg-raw-v1，后续逐行输入 gcg-message-pack-v1；`-` 从标准输入读取。每个完整消息包处理完后输出，重复或过期序号不重复应用。

- 无权重时输出 V2 行。legal_actions 包括常规行动、按实际骰子枚举的调和、按费用表判断的支付数量。费用表缺失则跳过枚举。开场及阵亡选人见 _capture_meta.active_choices。
- 有权重时只输出有候选的状态，best 是动作数组下标。missing_card_vectors 指出模型缓存缺少的卡牌。相邻快照可能对应同一决策，接口不执行动作。
- audit 只比较行动、可辨识目标、支付数量，命中不代表其余规则已补全。
- gcg_service.Board 还原可见状态，协议层保留收到的字段，模型输入层排除对手隐藏牌身份及骰面。还原仍为实验性，不能将缺失历史计数器、牌库顺序等未知值当作已知；检查 warnings、skipped_numbers、decision_ready。
- Piovium @gi-tcg/core 0.23.0 在子进程中运行：Python 保留费用、实例和计时，Node 只按可见信息重建临时局势并返回规则候选。模型卡面缓存独立于模拟器版本。这是当前 7.3 的适配，不承诺锁定只接受 7.3。

## 批量差分测试

使用 Piovium 原生 RPC 作为答案，生成合成的玩家视角快照。快照另记己方无序初始牌组与本回合已用技能。局面包含可见手牌、己方骰面、公开区域和脱敏对手手牌槽位；费用表由原生候选提取。脚本不测试真实抓包传输或完整增量还原。

```powershell
# 预组；也可换成下面的赛事卡组池
node arena/piovium/benchmark.mjs 22 > runs/native73.jsonl
python -m arena.gcg_benchmark runs/native73.jsonl > runs/native73-report.json
```

赛事卡组池 `data/arena/decks.jsonl` 每行含 id、characters、cards。先转为以 id 为键的对象，供抽样器读取，例如：

```powershell
python -c "import json; rows=(json.loads(x) for x in open('data/arena/decks.jsonl',encoding='utf-8')); pool={r['id']:{'characters':r['characters'],'cards':r['cards']} for r in rows}; json.dump(pool,open('runs/summit-decks.json','w'))"
```

`benchmark.mjs` 接受偶数副卡组。`--shuffle=<整数>` 控制固定洗牌，`--start=<起点>` 和局数决定分段。每副按相邻配对并交换上下座位各打一次，分片沿用同一 shuffle，范围为 [start, start+count)。示例（两名工作者各取一段，输出分开落盘）：

```powershell
node arena/piovium/benchmark.mjs 54 --decks=runs/summit-decks.json --shuffle=20261226 --start=0 > runs/pool-a.jsonl 2> runs/pool-a.stderr
node arena/piovium/benchmark.mjs 54 --decks=runs/summit-decks.json --shuffle=20261226 --start=54 > runs/pool-b.jsonl 2> runs/pool-b.stderr
python -m arena.gcg_benchmark runs/pool-a.jsonl runs/pool-b.jsonl --start 0 --count 54 --start 54 --count 54 --output runs/pool-report.json
```

示例分两片各跑 54 局；实际耗时和对局长度随卡组变化。先检查赛事池行数，按卡组数取应运行的局数；--start/--count 的范围必填才能核对缺失、重复和额外分片。完整池每副有一次上方座和一次下方座，这是合成轨迹抽样，不是逐动作穷举或真实游戏协议验证。

对比按动作类型、技能或手牌槽位、原生 RPC 显式给出的目标 ID 以及调和目标骰面形成集合。相同动作的不同支付方案只算一次。未模拟手牌专属效果与调和映射，因此部分不可用项或被改动的候选可能不同。

报告同时给出 exact（必须逐字一致）、normalized_exact（把原生 RPC 留空、默认攻击对方出战角色的技能主伤害目标显式化）、hit/miss/extra 和按动作分类。只有 exact 与 normalized_exact 都等于 totals.states，issues、warnings 与 coverage 的 missing/extra/incomplete 均为空，且分片和座位覆盖符合预期，才表示此抽样没有发现候选集合差异。issues 列出差异的具体 game、step、卡牌稳定 ID 或动作类型；implicit_target_skills 统计比较时原生 RPC 未显式给出主目标的技能数（按双方计算）。coverage 核对收到的局号、分片和完整步号，并按合成夹具携带的赛事卡组编号统计不同卡组及双座覆盖，跨分片重复按携带该编号的观测核对。它不把开局抽到的手牌当作完整牌组。它不代表技能伤害、合法目标可选性或出牌策略正确。

新版夹具在结算完毕后才标记最后一条记录为 final_step。旧夹具缺少该字段时无法识别尾部截断。previousSwitch 只记录上一步是否主动切人。checks 保存原生费用、支付骰数和行动速度，只用于核对答案。

strict_states 是携带 checks 的局面数，strict_exact 要求归一化动作集合一致，且所有匹配的支付变体均通过费用、骰面库存、支付要求和行动速度检查。允许不同的合法支付方式，不要求和原生推荐选择相同，也不检查是否穷举所有付费组合。旧夹具需重新生成才能做严格检查。合成快照提供己方牌组、技能记录和费用报价，不能替代真实增量消息的还原测试。
