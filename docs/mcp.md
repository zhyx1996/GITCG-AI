# 用 MCP 接入一名牌手

先按主文档准备模拟器与卡面缓存。完整测试还会挑战临场变招，需要 Node.js 和 `python -m agents.prepare` 准备的第三方脚本。用项目虚拟环境运行以下命令，工作目录为仓库根目录。

```powershell
python -m pip install -r requirements-mcp.txt
python -m unittest arena.test_mcp
```

在支持 stdio 的客户端中设置工作目录为本仓库，命令使用项目虚拟环境的 Python，参数为 `-m arena.mcp_server`。显式选择 transformer 时，默认从项目发布配置解析权重，空闲时可用 state() 查看 default_transformer；可用 `--checkpoint` 指向其他本地权重。每个客户端独享一个进程和一个座位。服务不监听网络端口，不需要模型密钥。客户端自行管理模型、会话和推理预算。

以下为客户端配置示例，需替换两个路径占位符。

```json
{
  "mcpServers": {
    "piovium": {
      "command": "<项目虚拟环境的 Python 可执行文件>",
      "cwd": "<仓库根目录>",
      "args": ["-m", "arena.mcp_server"]
    }
  }
}
```

## 给 Agent 的任务

> 作为七圣召唤牌手，先用 rules 阅读规则，用 state 确认没有未完成的本局，用 decks 获取 11 套强势牌组，按 [DSH 轮换规则](mcp-dsh.md) 配对。调用 start_game 时明确填写 opponent="transformer" 和 opponent_deck，在同一会话内打到 finished。每次阅读当前局势和候选，按需用 definitions 查定义。考虑对手可能响应和先后手，局势变化时及时调整计划。每次用 play 提交最新 decision、一个 action 编号和一句中文 reason。可附 strategy、round_plan、action_sequence_plan 简短目标。只依据工具返回的可见信息行动。

- `start_game` 示例为 `{"deck":"iansan","opponent":"transformer","opponent_deck":"kaveh","seat":0,"concise":true}`。默认镜像，可指定 `opponent_deck`。支持 rule、dstcg、expert 和已配置的 transformer。expert 不支持 bench。
- 默认每步附卡面说明。精简模式只列名称，调用 `definitions` 时传入 `{"ids":[1407]}`。牌表来自公开预设，按定义编号排序。
- `play` 会等到模拟器处理完对方和强制动作，直接返回下一决策或结果。响应丢失时用 `state` 恢复，不能重复提交旧编号。每步编号独立，目标和来源编号也仅在该步有效。
- 换牌、出战、重投等非行动请求由原有流程处理。进程退出会丢失未完成对局。使用 `abandon` 并传入 game_id 可提前结束。
- 终局在 `runs/mcp/<game_id>/` 保存本方决策及报告，使用 `--output` 可更换目录。记录标签为 agent，未自动纳入训练。客户端应限制牌手仅使用本服务，避免让同一会话接触观战文件或对方座位。

### 训练与视频记录

底层临场变招脚本有 raiden、iansan、moonbloom、mozailu、ailin、consecrated 六套。交互端仅开放强势池内的交集。调用 `decks(name)` 可检查返回的 `expert` 标记。使用其他卡组挑战临场变招时，需显式指定支持的 `opponent_deck`。轮换脚本与赛事卡组淘汰互相独立。

归档时保留按槽位对应的 `own_modifiers` 和可见实体的 `card_details`。旧记录缺失的附件不补全。`report.json` 包含双方初始牌序，`spectator-private.json` 和双方决策文件也可能包含私有信息。它们只能用于赛后复盘，不可作为决策输入。预览和后续状态仅作训练标签。

每次 `play` 提交最新 `decision`、一个 `action` 编号和一句中文 `reason`。首次行动前填写 `strategy`，每回合首次行动填写 `round_plan`，每段连续快速行动填写 `action_sequence_plan`。局势变化后在下一次 play 更新计划。

终局会在 `runs/mcp/<game_id>/` 保存 `agent.jsonl`、标准化 `training.jsonl` 和 `report.json`。调用 `recording(game_id)` 获取相对路径。`training.jsonl` 只含行动座位可见状态，可作为训练素材候选，仍需按胜率、合法性和来源筛选。视频制作可用 `agent.jsonl` 的字幕字段配合 studio 观战回放。

把已完成的 MCP 对局整理为统一素材时，将各对局目录传给导入器：

```powershell
python -m nextgen.mcp_archive runs/mcp/<game-id> --out runs/training-material/<archive-name>
```

导入器核对步数、候选动作、原因和多候选选择，并拒绝把对手隐藏手牌或骰色写入候选。MCP 来源默认标为 `value/opponent-pool`，`imitation_weight` 为 0；只有另行确认模型和策略质量后，才应建立独立的行为克隆集合。现有离线训练入口按无序牌组对划分，同牌组镜像对局可能整体进入验证分区，导入报告会保留该划分行为。

### DeepSeek Harness 提示词

[完整版 · DSH 挑战 Transformer（视频与训练采集）](mcp-dsh.md) 包含三层计划、每次只提交一个动作、跨回合复核和终局归档要求。每局按 Unix 时间戳生成并记录新的 seed。

```text
你是《七圣召唤》的牌手。使用 Piovium MCP 工具完成一整局对战。
先调用 rules 和 state，已有本局就续打。新局按 docs/mcp-dsh.md 的轮换规则从 decks() 配对，调用 start_game 时必须明确传 opponent="transformer"、双方牌组和新的 seed。
只根据工具返回的当前行动方可见信息行动。每次 play 必须使用最新 decision 和一个候选 action 编号，reason 用一句中文说明这一步的目的。
首次获得行动权时填写 strategy，说明整局方向。每个新回合第一次行动时填写 round_plan，说明本回合如何应对双方角色、召唤物、手牌、骰子和行动权。连续快速行动的第一次填写 action_sequence_plan，说明这段连续行动的目标。局面变化后重新检查并更新计划，计划可以中途修改。
不要输出候选编号以外的自造动作，不要重复提交过期 decision。遇到响应丢失先调用 state。直到工具返回 finished，再调用 recording 保存训练素材路径。
```
新启动的 MCP 进程在动作选定后按合法候选顺序保存 preview_v1。缺少可用预览的候选记为 null。training.jsonl 保存 Agent 侧标签，对阵 Transformer 时 decisions.jsonl 还保存双方标签。旧记录缺失此字段时跳过预览监督。
