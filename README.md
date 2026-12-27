# 七圣召唤 AI · Piovium

基于 [Piovium](https://github.com/piovium/genius-invokation) 的七圣召唤 AI 实验项目。可以让不同策略自动对战、通过 MCP 让 Agent 当牌手，也可以训练 Transformer 并回放对局。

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
| 训练或评测模型 | [训练路线](docs/roadmap.md) · [离线实验](docs/offline.md) |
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

`arena.match` 示例默认使用 7.2 规则。候选动作交叉验证使用 Piovium 7.3，检查动作、目标、费用、支付和行动速度。模拟器快照测试不能覆盖真实对局中的消息缺失，实战还原仍用于离线复盘。

策略只读取行动方可见的信息，对手隐藏手牌、骰面和牌库顺序不进入模型。全知观战记录单独保存，分享回放前请检查其中的私有信息。
