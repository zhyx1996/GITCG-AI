AI绝赞Vibe Coding中……

---

# 七圣召唤 AI · Piovium

[官网规则资料](docs/README.md) · [Agent 通过 MCP 对战](docs/mcp.md)

`nextgen.stages value --split-value` 从六层模型复制末两层和最终归一化层给价值分支。价值预训练只更新该分支和价值头。后续 `nextgen.stages ppo` 自动识别分支并联合更新，包括共享的前四层。旧权重仍使用原网络。

基于 [Piovium](https://github.com/piovium/genius-invokation) 的无界面对战、教师决策采集和实体 Transformer 实验。使用 `gitcg==0.23.0` 和规则 7.2。模拟器对战不连接游戏客户端。Windows 下的 `capture-sidecar` 提供无 GUI 的七圣召唤网络状态采集服务，输出仍经过玩家视角输入层后才交给 AI。仓库不包含正式训练权重。

**直接阅读**　[七类 AI 对战与模拟器回放](agents/README.md) ·　[50 局复盘与评测](evaluation/README.md) · [卡组数据](data/arena/import.json) · [第三方来源](NOTICE.md)

需要从真实客户端读取七圣召唤局面时，先看 [`capture-sidecar/README.md`](capture-sidecar/README.md)。该服务只解码客户端收到的下行消息，不注入操作。对手隐藏手牌身份和骰面由客户端协议本身省略，模型输入仍通过 `visible-v1` 投影。

## 快速开始

使用 Python 3.11，在仓库根目录创建并激活虚拟环境。Windows 可用 `.venv\Scripts\Activate.ps1`，其他平台可用 `source .venv/bin/activate`。需要当前平台有可用的 gitcg 二进制包。

```sh
python -m venv .venv
# 激活虚拟环境后继续
python -m pip install -r requirements.txt
python -m baseline.baseline --verify
python smoke.py --replay --live
```

前两局是固定种子的接口验证样本，预期为 103 和 118 次行动。smoke 仅在内存里做一次 CPU 参数更新。输出写到 `baseline/generated/` 和 `runs/`，均不纳入版本控制。

### 新版模型和完整测试

```sh
python prepare.py --download
python -m unittest
python -m nextgen.smoke
python -m arena.check
```

首次准备会访问 GitHub 和 Hugging Face，按 [固定版本](nextgen/catalog.py) 获取源码归档和 BGE 编码器，校验权重及定义指纹，再生成本地向量和中文定义。已有输入可将 Piovium 源码归档放在 `.assets/piovium.tar.gz`，将编码器及分词文件放在 `.assets/bge/`，执行 `python prepare.py` 离线重建。只需阅读复盘时不用安装依赖。

### 本地模仿学习小实验

准备好上述资源及 `python -m agents.prepare` 后，在新目录运行：

```sh
python -m nextgen.pilot --out runs/local-pilot-01
python -m arena.match --p1 transformer --checkpoint runs/local-pilot-01/best.pt --p2 dstcg
```

CPU 试验使用 6 套临场变招预设与 12 套 DSTCG 赛事牌组，每组交换座位。按对阵组合分为 16 局训练、4 局验证、4 局测试。过滤唯一候选与回退动作，两方等权模仿。每局回放只在临时目录中生成。5 轮中按验证集动作负对数似然最低选取权重，输出 `best.pt` 和 `metrics.json`。再用同一套 bench 牌组对规则策略和 DSTCG 测试初始化与所选权重。只有随机种子和配对固定，洗牌仍有随机性。小样本结果只供检查训练流程。

### GPU 训练与并行采集

使用与项目依赖匹配的 CUDA 版 PyTorch。依次运行以下命令，输出目录须为新目录。只有训练进程需要 GPU，采集和实战使用 CPU。

```sh
python -m nextgen.local_data --workers 8 --pairs 250 --out runs/gpu500/samples
python -m nextgen.train_gpu runs/gpu500 --previous runs/local-pilot-01/best.pt
python -m nextgen.evaluate runs/local-pilot-01/best.pt runs/gpu500/best.pt --out runs/gpu500/arena.json
```

没有旧权重时省略 `--previous` 和最后一条命令。训练从随机初始化开始，旧权重只用于对照。每组由临场变招和 DSTCG 换座对战，前 80% 的组合训练，其余按 10% 验证、10% 测试。双方等权，跳过回退动作和唯一候选。相同预设可以跨组出现。关闭录像后只保留临时压缩样本，完成实验后可清理对应的 samples 目录。

GPU 训练使用 AdamW、学习率 0.0001、批大小 64、梯度裁剪 1，最多 10 轮，连续 3 轮验证策略损失未改善时停止。按验证损失选择权重，测试指标写入 metrics.json。实战使用七套预设镜像换座，每版分别对规则 Bot 和 DSTCG 各 14 局，使用 Top-p 0.8 采样。

### 价值训练、教师微调与自博弈

在 CUDA 环境中按以下顺序试验。每个阶段写入独立的新目录，上一阶段权重保持不变。将输入归档和教师样本目录换成本地相对路径。

```sh
python -m nextgen.stages value runs/gpu500/best.pt runs/stages/value --data archives/nesy-fm-v2-turn8-main-r2-battles.tar.zst
python -m nextgen.stages teacher runs/stages/value/best.pt runs/stages/teacher-old --data runs/teacher-candidates
python -m nextgen.stages ppo runs/stages/teacher-old/best.pt runs/stages/ppo
python -m nextgen.evaluate runs/gpu500/best.pt runs/stages/ppo/best.pt --intermediate runs/stages/value/best.pt runs/stages/teacher-old/best.pt --out runs/stages/compare.json --seed 66100 --repeats 2
```

- [GITCG-Bench](https://huggingface.co/datasets/Meowrium/GITCG-Bench-20261129) 的 battles 归档按 SHA-256 校验，流式读取前 256 局不同的 4.0 公开轨迹，每局最多抽 12 个行动阶段快照，末 32 局用于验证。只使用角色公开属性、当前回合及各区数量，不读取牌面、骰色或牌库顺序作为模型输入。旧规则的动作和局面转移不用于监督 7.2 策略。文本缓存仍为 7.2，旧版胜负只用于辅助训练。
- 教师按无序牌组对划分，优化动作、胜负及下一决策时的公开手牌数。可用 `--extra` 追加独立归档的新教师对局，先记录更新前的命中数再并入训练，拒绝重复对局及与验证集配对重叠的数据。前两个阶段按各自的验证损失选取权重，包括第 0 轮。请把单独评测的对局排除在输入外。
- PPO 使用当前策略双方独立采样，保留所有合法动作，以终局胜负为回报，减去采样前的胜率估计。每轮 8 局，每批数据更新两遍，裁剪范围 0.8 至 1.2，熵系数 0.01。检查 CPU 采样概率与 GPU 更新前的概率。两轮后 `best.pt` 是最后一次更新的候选权重，未按棋力筛选。评测遇到模拟器 invalid int32: NaN 时仅对该局最多重试两次，记录重试次数。

## 模型与数据边界

- [桥接层](bridge.py) 从当前玩家视角构造实体和合法候选，记录动作与引擎下标的映射。对手隐藏手牌、骰色、牌库顺序和后续标签不进策略输入。
- [新版策略](nextgen/policy.py) 使用 256 维、6 层、8 头 Transformer。冻结卡面文本向量与结构字段共同编码，结合有序目标和交叉注意力逐个候选打分。价值头和下一决策时对手公开手牌数为辅助输出。
- [历史](nextgen/history.py) 保存本方最近 32 次选择，从最近 16 条公开事件取对手动作，分别标记无记录、未观察到动作和局部缺失。
- [牌组池](arena/pool.py) 使用 4,332 副去重赛事牌组，支持留出卡牌和抽取历史策略快照。历史赛事版本与模拟规则版本不同。组牌参考见 [数据来源](NOTICE.md)。
- [旧版模型](legacy/model.py) 与 [新版实验](nextgen/) 分离。正式训练前应按整局拆分，并隔离留出卡牌及衍生定义。

## 真实客户端输入

Windows 客户端采集使用 [采集 sidecar](capture-sidecar/README.md)。它只保留 GGScanner 的 GCG 协议解码、传输与解密链路，没有 GUI 或账号数据扫描。后台入口需要管理员 PowerShell 访问 pktmon，并在隐藏窗口启动 sidecar，把已解码下行消息转换为模型输入：

```powershell
.\capture-sidecar\start-service.ps1
.\capture-sidecar\service-status.ps1
```

先启动服务，再启动或重新登录游戏。启动脚本需要管理员 PowerShell，服务本身在隐藏窗口后台运行。停止用 `.\capture-sidecar\stop-service.ps1`。当前 reducer 对若干附属状态和加骰变化仍标记为不完整，因此 `decision_ready` 保持 `false`，不能据此自动操作游戏。隐藏手牌身份和对手骰面在客户端下行数据中本来就是占位或空值，会由 `visible-v1` 输入层按玩家视角处理。

## 教师采集

先完成资源准备。默认离线模拟，不调用外部模型。把第二行的路径改成首行打印的相对目录。

```sh
python -m teacher.collect --games 2 --side alternate --strategy all --prompt-version teacher-7.2-r5
python -m teacher.verify runs/teacher/mock-RUN_ID
```

远程调用需显式选择 `--mode api`，提供 `--endpoint`、`--model`、`--max-calls` 和 `--token-budget`。远端使用 HTTPS 和进程环境变量 `GITCG_TEACHER_KEY`。默认沿用环境代理，`--route direct` 直连。回环接口不发送该密钥。请求会把当前玩家可见信息发送给所选服务，可能计费。

采集器的 r3 为默认规则提示，r4 使用固定系统前缀，r5 同时返回动作和一句中文目的。详见 [提示词构造](teacher/view.py) 与 [规则摘要](teacher/rules.py)。可选 `--retry` 允许特定错误原步重试两次。可选 `--reference-budget` 按每百万输入 0.30、输出 1.20 美元估算跨进程用量，账本位于被忽略的运行目录，无法代替服务商限额。不要把双方审计日志直接用作模型输入。

竞技场默认 r6，可在 `--api` 后加 `--prompt-version teacher-7.2-r5` 切回。用 `python -m teacher.collect --prompt-version teacher-7.2-r6 --strategy all --side both` 离线检查两席流程。r6 每次只选最新候选中的一步。每席独立保存整局战略和回合计划，换回合清空回合计划。连续决策追加已验证的动作、目的与最新可见局势，对方行动、跳过决策或换回合后重开对话。原始推理不回传。多轮输入按完整消息计预算。计划和序列编号仅写入审计及来源信息，自博弈无需教师计划。

## 复现范围

公开数据只保留评测所需的动作摘要、牌组标识和事后解释，未附完整局面、接口请求、内部推理或终局训练样本。交换座位时仍会独立洗牌。模型服务、路由和随机性会影响结果，无法逐步重现远程教师回答。

### 本地教师响应记录

API 返回非空文本字段 `reasoning_content` 或 `reasoning` 时，采集器会在运行目录单独写入 `provider-private.jsonl`，以 game、seat、step、request 关联。该文件可能含敏感信息，已加入 Git 忽略列表，不要随运行目录上传。没有返回这些字段时不会补写。文件内容不进入训练行或复盘导出。
