# 八类行动策略与公开回放

从仓库根目录运行。先按[主文档](../README.md)安装 Python 依赖并运行资源准备。使用 BetterGI 策略需要 Node.js（验证版本 24）。第三方脚本和权重仅下载到被忽略的本地目录，不随仓库再分发。

```sh
python -m agents.prepare
python -m unittest
python -m arena.match --p1 expert --deck1 moonbloom --p2 dstcg
python -m arena.match --p1 transformer --p2 rule
python -m arena.match --p1 bench --p2 expert --deck2 raiden
python -m arena.match --p1 bettergi --strategy1 "雷神柯莱刻晴" --p2 rule
python -m arena.showcase
```

单局命令打印输出目录。打开其中的 index.html 可查看行动前局势、时间线及结算后终局。showcase 生成八场离线回放和索引。报告中的 methods 标注真实决策来源。默认洗牌独立，seed 不保证重现起手。只分享 HTML 和 reports.json；actions、decisions 与 provider-private 等文件留在本地，包含私有视角或接口信息。

| 名称 | 来源及边界 |
|---|---|
| rule | 固定优先级，先技能再出牌，适合作接口对照。 |
| openshen | [Open-Shen 默认行为树](https://github.com/KingRainbow44/Open-Shen/tree/9fdc74e6d4e25f88d78d42938186544ab8aed368/crates/open-shen-gcg-engine/src/ai) 的 Python 适配，使用 Piovium 合法动作。|
| expert | [临场变招 2.1.4](https://github.com/babalae/bettergi-scripts-list/tree/67812d0863ca7a414d8ff943a4059f06e12fefbe/repo/js/七圣召唤全自动打牌（实时计算临场变招）)，巨鲸也是咸鱼，作者注明 GPL-3.0。仅执行对应牌手的 core 和 strategy，接入换牌、重投和行动，使用模拟器观测更新记忆。可用牌组 raiden、iansan、moonbloom、mozailu、ailin、consecrated。脚本建议无法映射时计入 fallback。 |
| dstcg | [牌圣 2.4.0](https://github.com/babalae/bettergi-scripts-list/tree/67812d0863ca7a414d8ff943a4059f06e12fefbe/repo/js/DSTCG)，提瓦特钓鱼玳师。使用原始向量函数、MLP 参数、专家评分和选择逻辑。候选由 Piovium 提供，伤害、反应、手牌价值、威胁和场上状态特征由适配器近似计算，无法保证与原版完全一致。 |
| bench | [GITCG-Bench](https://huggingface.co/datasets/Meowrium/GITCG-Bench-20261129) 标注 AGPL-3.0。采用 Qwen3.8 Flash d2 r1 通用计划 d1e9283f90bb（班尼特、刻晴、可莉）。解释器按步检查 28 条规则与 5 个意图，威胁和斩杀为估算，未复刻原版预测、采样、意图持续状态及对手专用分支。原计划按 4.0 生成，实际执行 7.2。 |
| transformer | 仅推理。固定种子初始化，冻结参数，Top-p 0.8，无训练权重。 |
| llm | 显式配置兼容 Chat Completions 的服务。每个多选行动请求一次，默认 r6 维护整局战略、回合计划和本方连续行动对话。预算耗尽或非法响应重试未解决时中止。 |
| bettergi | 从 BetterGI“七圣召唤七日历练全自动/牌组策略”导入的 11 套文本技能序列。通过 `--strategy1/--strategy2` 选择策略。按切人、技能、烧牌调和的顺序执行，能量不足或当前步骤无法完成时结束回合。当前使用策略角色和合法外壳牌组，尚未解码分享码中的完整行动牌。 |

主接口是行动选择，唯一合法动作直接通过。除上面明确写出的专用回调，非行动阶段沿用基线，包括额外选择和被击倒后选择出战等。骰子付款由桥接层确定。所有策略均不能读取另一座位的私有牌面。模拟器独立处理效果与终局，UI 不参与策略执行。

## API 对战

在 `--api` 后使用 `--reasoning-effort low` 或 `--reasoning-effort high` 固定推理强度。r6 默认使用 `adaptive`，每席每回合首次制定计划请求 high，之后沿用或修订时请求 low。采集器也支持这些选项，与 `--no-thinking` 互斥。日志中的 `requested_effort` 只记录请求值，实际支持情况取决于上游。

用 `python -m teacher.archive runs/teacher runs/matches/magpie-r6-dstcg --out runs/teacher-candidates` 汇总已完局的本地教师样本。输入目录只选可信真实对局，评测保留集单独存放。仅取 API 教师的多选决策。清单保存牌组与来源，样本按整局散列分组，权重暂统一为 1。正式使用前仍需按牌表和衍生定义过滤留出卡、划分训练与测试，并按来源设置权重。

下方示例为占位地址，实际服务可能产生费用。--api 之后的参数传给教师采集器。远端密钥只用进程环境变量 GITCG_TEACHER_KEY。回环 HTTP 不携带该密钥。

```sh
python -m arena.match --p1 llm --p2 rule --api --mode api --model MODEL_ID --endpoint https://example.invalid/v1/chat/completions --max-calls 150 --token-budget 1500000 --output-tokens 2048
```

## BetterGI 接口预留

[bettergi.js](bettergi.js) 的 createDecisionBridge(send) 接受宿主提供的异步字符串传输函数。对接 python -m agents.inference 的标准输入输出，每行一条 JSON。请求 schema 为 gitcg-visible-v1，request_id 为局面版本，row 使用 [observe](../nextgen/features.py) 的相对实体、公开历史、己方历史、资源及候选。响应 action 是当前列表的零基下标，trained 标明是否加载了训练权重。调用 choose(id,row,handles) 得到同序操作句柄。局势变化时调用 invalidate()，过期结果和越界下标会被拒绝。

尚未实现画面识别、候选提取、BetterGI 进程通信和点击执行，宿主需要保证输入只包含可见信息。第三方决策模块只接受预先核对过的散列；请勿对来源不明的 JS 关闭校验。

## Benchmark 选择依据

从 [主赛归档](https://huggingface.co/datasets/Meowrium/GITCG-Bench-20261129/tree/main/archives) 的 measure/results.symmetric.json 取 15,960 场，按作者、牌组、修订版分别计胜，平局计入总场次。过滤 p1、p2 斜杠前作者相同的对局后剩下 13,440 场。60 个组合各 448 场，qwen3.8-flash/d2@r1 以 329 胜居首。保留同作者对战时也居首，392 胜 / 532 场。原榜衡量整套策略组合，本地只加载 general.r1.json，不输入对手牌表。更新旧环境需重新运行 python -m agents.prepare。

## Piovium 棋盘录屏

运行单局后，将命令中的目录替换为本次输出目录。

~~~sh
python -m arena.studio runs/matches/<目录名>
~~~

浏览器打开 http://127.0.0.1:8722/ 。首次运行校验并缓存 @gi-tcg/web-ui 0.22.1，棋盘图片由浏览器联网加载。只在本机提供页面、组件和脱敏 board.json。旧对局缺少棋盘快照，需重新对战。Ctrl+C 停止服务。

16:9 画面，下方为第一席。每次行动展示行动前局势，最后一帧展示第一席视角的结算。双方手牌、牌堆与骰面均遮蔽。仅切换快照，不含逐事件动画。可先播放一遍预热浏览器缓存。Home 回到开局，方向键逐步，空格暂停或播放，F 全屏，H 隐藏或恢复控制条。录屏发布前请自行确认素材使用要求。

### 全知观战与结算动画

新对局还会生成 spectator-private.json。它包含双方手牌和骰面，仅供赛后观战，禁止用作策略输入。默认 studio 仍只加载脱敏快照。全知模式使用独立端口，例如在 PowerShell 中运行

~~~powershell
$match = Get-ChildItem runs/matches -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'spectator-private.json') } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m arena.studio $match.FullName --spectator --port 8723
~~~

访问 http://127.0.0.1:8723/ 。服务只监听本地回环地址，其他本机程序也能访问。录屏会展示双方手牌及骰面，不要分享包含私有数据的整个目录。

新录制的观战从发牌前开始，依次展示起手换牌、首发角色、每回合投骰和重投。顶部标注换牌数、出战角色与选中重投的骰面（万代表万能元素）。原版观战模式隐藏玩家操作弹窗。旧版全知记录从发牌后开始，缺失的重投骰面仅显示数量。调用 Piovium web-ui 的 createClient 和 oppController，运行时在内存中启用 spectatorMode，并等待 notify 队列完成。无需修改安装包。播放间隔是每个行动前的停留时间，结算动画保持原速。暂停等待当前事件播完。拖动、方向键和 Home 定位到行动前快照，跳过的事件不会补播，内置历史可能与定位后进度不一致。需要完整历史时刷新页面后顺序播放。旧的 board.json 无法补出结算过程。


## Open-Shen 默认策略

参考 Open-Shen（AGPL-3.0）默认行为树的优先级独立实现。起手换重复牌，保留万能骰和存活角色对应的元素骰，按血量与可用骰数选出战。技能按指定元素和能量费用加分，随后考虑出牌、切换到能攻击的角色、每回合至多一次调和及结束。分数相同时技能优先于出牌。同类同分目标取首个合法候选。仅使用行动方可见信息。

未加载 NPC 专属 XML、CardAi、SkillAi 和目标排序表。支付使用 Piovium 推荐组合，切人后的技能可用性按公开卡面费用估算，无法完整预判减费和特殊状态。评测代表本适配版。

```sh
python -m arena.match --p1 openshen --deck1 iansan --p2 expert --deck2 iansan
python -m arena.openshen_eval --checkpoint runs/ppo-g-v1/G1/last.pt --out runs/openshen-example
```

MCP 重启后可指定 `opponent="openshen"`。默认评测对四个对手各用六套预组、三种种子、双方相同洗牌顺序并换座。输出逐局 games.jsonl 和汇总 summary.json，胜负均从 openshen 视角统计。
