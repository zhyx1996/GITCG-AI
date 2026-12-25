# 七圣召唤 AI · Piovium

基于 [Piovium](https://github.com/piovium/genius-invokation) 的无界面对战和实验项目。仓库包含多类出牌 AI、自研 Transformer、教师对局采集、MCP 牌手接口、真实客户端局势采集以及观战回放。

**当前阶段**：以 V2 Transformer 为主线，使用在线 PPO、原生预览辅助监督和低权重教师模仿继续提升多卡组棋力。训练与评测计划见 [路线文档](docs/roadmap.md)，当前进度和结果以运行日志及评测报告为准。

## 快速开始

需要 Python 3.11。运行 BetterGI 导入策略还需要 Node.js 24。建议使用项目内的虚拟环境，Windows 激活命令为 `.venv\Scripts\Activate.ps1`。

```powershell
python -m pip install -r requirements.txt
python prepare.py --download
python -m nextgen.smoke
python -m unittest
```

`prepare.py --download` 会按固定版本获取 Piovium 源码和冻结的 BGE 文本编码器并校验文件，产物位于被忽略的 `.assets/`。本地运行 BetterGI 导入策略前再执行 `python -m agents.prepare`。CPU 可用于采样和验证，GPU 训练需要安装与环境匹配的 CUDA 版 PyTorch。

## 常用入口

| 目标 | 入口 |
|---|---|
| 运行某类 AI、对战、公开回放与录屏 | [策略与回放说明](agents/README.md)，命令为 `python -m arena.match` |
| 让 Agent 通过 MCP 选牌、出牌和复盘 | [MCP 牌手](docs/mcp.md)，服务入口为 `python -m arena.mcp_server` |
| 查看官方规则资料 | [规则资料索引](docs/README.md) |
| 在 Windows 上采集真实客户端局势 | [采集 sidecar](capture-sidecar/README.md)，不提供 GUI |
| 查看模型设计、训练阶段和待办 | [路线文档](docs/roadmap.md)、[离线训练记录](docs/offline.md) |
| 制作观战视频 | [公开回放与全知观战](agents/README.md#piovium-棋盘录屏)，入口为 `python -m arena.studio` |

`arena.match` 默认对局结束后生成 HTML 回放。例如运行 `python -m arena.match --p1 expert --deck1 moonbloom --p2 dstcg`。策略边界和第三方策略的牌组支持范围见 [策略说明](agents/README.md)。MCP 对局会保存可见局势、行动、原因和计划，可用 `python -m nextgen.mcp_archive` 整理为训练素材。

## 当前模型

正式 V2 实现位于 [nextgen/ledger_policy.py](nextgen/ledger_policy.py)，当前约为 **2,007 万参数**。

- 384 维、8 头、8 层的门控残差编码器，配合两层动作交叉注意力解码器，使用 RMSNorm、QK-Norm 和 SwiGLU。
- 独立价值分支读取全场表示。输出的 sigmoid 尚未校准，应称为价值分数，不能直接当作真实胜率。
- Preview Head 预测候选动作对双方角色造成的即时变化，并通过门控反馈参与动作评分。原生模拟器预览只作为训练标签，推理不读取标签。
- `CardLedger` 记录己方牌组和弃牌、双方公开打出的牌以及秘传使用情况，不再输入近期行动序列。
- 卡面使用冻结的中文文本向量和结构化字段。秘传、共鸣、天赋、阵营等类别作为属性参与编码，不手工规定其战术价值。

模型代码支持随机初始化、预览监督、价值学习、教师模仿、在线 PPO 和独立实战评测。权重、优化器状态、原始对局与向量缓存保存在不随仓库分发的 `runs/` 和 `.assets/` 中。近期实验记录见 [路线文档](docs/roadmap.md)。

## 仓库结构

| 目录 | 内容 |
|---|---|
| `nextgen/` | V2 模型、特征与卡牌记录、训练、PPO 和评测 |
| `arena/` | 模拟器对战、MCP、可见状态投影、观战回放与视频工具 |
| `agents/` | 规则 Bot、临场变招、DSTCG、Open-Shen、Bench、LLM 等策略适配 |
| `teacher/` | 教师提示词、API 采集、对局归档与校验 |
| `capture-sidecar/` | 基于 GGScanner 传输实现的客户端下行协议采集与解码，Rust sidecar 和 Python 服务 |
| `data/` | 赛事牌组池、BetterGI 文本策略来源和卡牌资料 |
| `evaluation/`、`docs/` | 历史对照记录、规则、MCP 和训练说明 |

## 可见信息与分发边界

- 出牌 AI 只读取当前行动方的可见信息。对手隐藏手牌身份、骰面、牌库顺序及未来事件不进入策略输入。
- 全知观战日志与 AI 输入分开保存。公开视频或回放前应只分享经过检查的产物，原始 `actions`、`decisions` 和供应方原始输出可能包含私有信息。
- 采集 sidecar 只接收本机已解密的客户端下行数据并还原状态，不注入操作。当前 reducer 仍有未完整还原的附属状态和数值变化，`decision_ready` 保持 `false`，不能据此自动操作游戏。
- 仓库不提交训练权重、第三方脚本和模型原始权重、API 密钥、cookie、原始抓包、账号数据或私有对局。静态协议材料随采集 sidecar 分发，用途和校验方式见 [采集说明](capture-sidecar/README.md)。

第三方来源、固定版本和许可信息见 [NOTICE.md](NOTICE.md)。本项目与米哈游、GGScanner 或任何第三方 AI 服务没有官方关联。
