# 七圣召唤 AI · Piovium

基于 [Piovium](https://github.com/piovium/genius-invokation) 的七圣召唤 AI 实验项目。可以让不同策略自动对战、通过 MCP 让 Agent 当牌手，也可以训练 Transformer 并回放对局。

## 当前模型

[**V3.3 可见局势编码**](docs/v3.md) 在 V3.2 上增加 7,681 个参数，将己方手牌的增减费、强化、不可调和、无效化等信息送入模型。兼容旧模型。V3.3 已完成四轮 PPO，支持从本人和 MCP 胜局进行辅助模仿学习。详见[输入审计与训练记录](docs/v33-audit.md)。

[**V3.2 通用支付**](docs/v3.md) 继承 V3 的卡组与局势编码、三段未来预测和门控。模拟器提供合法动作，模型同时选择动作及支付骰子。对手手牌、骰面和牌库顺序保持隐藏。支援牌进度、特殊能量和技能费用仍是输入，支付评分不按卡名预先计算收益。

| 版本 | 参数量（不含 BGE） | 实验状态 |
| --- | ---: | --- |
| V3 | 21,686,630 | Full01 完成 4,096 局 PPO 和独立评测 |
| V3.1 | 21,982,724 | 保留作专项预测对照 |
| V3.2 | 21,573,023 | 首轮 16,384 局完成，临场变招独立评测 883/1,776（49.72%） |

[训练与迁移命令](docs/v3.md) · [采样参数与实验结果](docs/sampling.md) · [训练路线](docs/roadmap.md)。训练和部署独立，生成权重不会替换 MCP 或网页对手。仓库不分发训练权重，复现实验需要对应本地素材。

## 七圣助手

Windows 已配置项目虚拟环境后，双击 [七圣助手.cmd](七圣助手.cmd) 打开本地面板。优先用 Edge 应用窗口，缺少 Edge 时使用默认浏览器。面板只监听本机随机端口。对战大厅连接 8799，实时建议连接 18763。推理需要另外准备权重和卡面缓存。实时建议读取已有采集服务写入的玩家快照，面板不启动采集器，也不安装 BetterGI 脚本。

## BGE 对照实验

训练实验页读取本机的 `runs/bge-formal01`、`runs/v3-warm-full01` 和 `runs/v3-online-full01`。复现实验需要原始 Multi-01 对局、对应版本资产和 CUDA。第一条训练命令要求输出目录尚不存在，第二条评测命令支持从已有对局继续。

```powershell
$env:GITCG_RULES = "v7.3.0"
python -m nextgen.bge_pilot runs/v2-multi-01 runs/bge-formal01 --compare
python -m nextgen.bge_matches runs/bge-formal01
```

三组共享划分和采样，每轮每个有样本的训练定义抽一个局面。实战固定 V2 Multi-01 Last，只替换文本向量。按牌表 ID 排除本轮训练出现的牌表，角色组合可以重复。配对差值和按种子重采样的区间写入 `paired.json`。

## 本地对局素材

助手的「对局记录」页默认开启自动保存，下局生效。开关仅影响以下归档，不控制外部数据源。模拟器完整对局保存在 `runs/human`，包括双方决策、起手选择和洗牌记录。运行建议服务后，从新开局的已解码快照开始，游戏局势写入 `runs/game-records`。中断局仅保留可见局势。完整局的动作按行动前候选和实际事件对齐，候选集可能不全，唯一匹配也需要抽查。

运行 `python -m arena.recording` 将当前可用素材导出为 `runs/training-material/local-*.jsonl`。每份是全量导出，请勿重复拼接。默认仅保留模拟器人类和游戏建议模式下有多个候选的普通决策，包括胜局和败局。建议模式可能受模型提示影响。训练前按对局分组划分验证集，不要将同一局拆开。

## 跑一局

使用 Python 3.11。以下命令在仓库根目录执行，示例使用两个本地策略，无需 API 密钥或训练权重。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python prepare.py --download
python -m arena.match --p1 openshen --p2 rule --seed 42
```

首次准备会下载 Piovium 源码和冻结的 BGE 文本编码器，缓存位于 `.assets/`。对局结束后，终端会打印结果和 `runs/matches/` 下的回放目录。示例固定种子以便复现，普通对战可换用其他种子。

## 常用入口

| 想做什么 | 从哪里开始 |
| --- | --- |
| 更换 AI、指定牌组、录制观战视频 | [策略与回放](agents/README.md) · BetterGI 策略另需 Node.js 24 和 `python -m agents.prepare` |
| 让 Agent 选牌、对战和复盘 | [MCP 牌手](docs/mcp.md) · 另装 `requirements-mcp.txt` |
| 训练或评测模型 | [V3 系列](docs/v3.md) · [采样评测](docs/sampling.md) · [训练路线](docs/roadmap.md) · [离线实验](docs/offline.md) |
| 从已解码的对局记录还原局势、核对候选动作 | [局势还原与交叉验证](arena/piovium/README.md) · [离线复盘](arena/gcg_review.py) |
| 查询规则与项目来源 | [规则资料](docs/README.md) · [第三方声明](NOTICE.md) |

## 目录

| 目录 | 用途 |
| --- | --- |
| `agents/`、`arena/` | 出牌策略、对战、MCP 和局势还原 |
| `nextgen/`、`teacher/` | 当前模型、训练与教师数据采集 |
| `baseline/`、[legacy/](legacy/README.md) | 模拟器基线和早期模型复现 |
| `data/`、`evaluation/` | 牌组、规则数据和评测样本 |
| [film/](film/README.md)、[bettergi/](bettergi/README.md) | 视频制作与本地建议工具 |
| `.assets/`、`runs/` | 本地资源和实验产物。后者含权重和原始对局，请勿整目录清理 |

## 模型与验证范围

[V2 Transformer](nextgen/ledger_policy.py) 约有 2,007 万参数。模型根据当前可见局势和累计出牌记录，为每个合法动作打分。预览头预测动作的即时效果，价值头输出尚未校准，不能直接当作胜率。训练采用预览监督、教师模仿和在线 PPO。训练权重及本地对局记录不随仓库分发。

以 `python -m arena.match` 直接启动时默认使用 7.3 规则。复现实验请在导入模块前设置 `GITCG_RULES`。候选动作交叉验证使用 Piovium 7.3，检查动作、目标、费用、支付和行动速度。模拟器快照测试不能覆盖真实对局中的消息缺失，实战还原仍用于离线复盘。

策略只读取行动方可见的信息，对手隐藏手牌、骰面和牌库顺序不进入模型。全知观战记录单独保存，分享回放前请检查其中的私有信息。
