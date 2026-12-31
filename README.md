# 七圣召唤 AI · Piovium

基于 [Piovium](https://github.com/piovium/genius-invokation) 的七圣召唤 AI 实验项目。可以让不同策略自动对战、通过 MCP 让 Agent 当牌手，也可以训练 Transformer 并回放对局。

## 当前模型

[**下载 V3.3 PPO-05 Last**](https://github.com/zhyx1996/GITCG-AI/releases/tag/v3.3-ppo-05) · [输入审计与训练记录](docs/v33-audit.md) · [训练路线与搜索实验](docs/roadmap.md)

第五轮训练 4,096 局，最后一批在临场变招独立评测中胜 984/1,618 局（60.82%）。模型使用全参数微调后的 BGE 卡面向量，能读取手牌费用变化、强化、不可调和和无效化等信息。此权重未训练实验性的单步预演输入。

在全新检出目录按下方「跑一局」安装依赖、运行 `python prepare.py --download`，再将发布包解压到仓库根目录，保留 `.assets/` 和 `runs/` 层级。运行 `python -m arena.play` 并打开 http://127.0.0.1:8801/ 。已有训练目录请使用独立副本，避免覆盖本地向量或训练记录。

[**V3.2 通用支付**](docs/v3.md) 继承 V3 的卡组与局势编码、三段未来预测和门控。模拟器提供合法动作，模型同时选择动作及支付骰子。对手手牌、骰面和牌库顺序保持隐藏。支援牌进度、特殊能量和技能费用仍是输入，支付评分不按卡名预先计算收益。

| 版本 | 参数量（不含 BGE） | 实验状态 |
| --- | ---: | --- |
| V3.3 | 21,580,704 | 第五轮 Last，使用 7.3 规则 |
| V3 | 21,686,630 | Full01 完成 4,096 局 PPO 和独立评测 |
| V3.1 | 21,982,724 | 保留作专项预测对照 |
| V3.2 | 21,573,023 | 首轮 16,384 局完成，临场变招独立评测 883/1,776（49.72%） |

[训练与迁移命令](docs/v3.md) · [采样参数与实验结果](docs/sampling.md)。MCP 和网页默认选择通过完整性检查的已完成轮次。显式传入 `--checkpoint` 可以固定版本。

## 七圣助手

Windows 已配置项目虚拟环境后，双击 [七圣助手.cmd](七圣助手.cmd) 打开本地面板，或双击 [人机对战.cmd](人机对战.cmd) 直接选牌。对战大厅使用 8801，实时建议使用 18763。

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
| `data/`、[早期教师评测](docs/archive/teacher-evaluation/README.md) | 牌组、规则数据和历史评测样本 |
| [film/](film/README.md)、[bettergi/](bettergi/README.md) | 视频制作与本地建议工具 |
| `.assets/`、`runs/` | 本地资源和实验产物。后者含权重和原始对局，请勿整目录清理 |

## 模型与验证范围

模型根据可见局势和累计出牌记录为合法动作打分。价值头输出尚未校准，不能直接当作胜率。发布包仅供推理，未附带优化器状态和私人对局。

以 `python -m arena.match` 直接启动时默认使用 7.3 规则。复现实验请在导入模块前设置 `GITCG_RULES`。候选动作交叉验证使用 Piovium 7.3，检查动作、目标、费用、支付和行动速度。模拟器快照测试不能覆盖真实对局中的消息缺失，实战还原仍用于离线复盘。

策略只读取行动方可见的信息，对手隐藏手牌、骰面和牌库顺序不进入模型。全知观战记录单独保存，分享回放前请检查其中的私有信息。
