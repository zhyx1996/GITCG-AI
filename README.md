# 七圣召唤 AI · Piovium

基于 [Piovium](https://github.com/piovium/genius-invokation) 的无界面对战、教师决策采集和实体 Transformer 实验。使用 `gitcg==0.22.1` 和规则 7.2。只处理模拟器的行动选择，不连接游戏客户端。仓库不包含正式训练权重。

**直接阅读**　[七类 AI 对战与模拟器回放](agents/README.md) ·　[50 局复盘与评测](evaluation/README.md) · [卡组数据](data/arena/import.json) · [第三方来源](NOTICE.md)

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

## 模型与数据边界

- [桥接层](bridge.py) 从当前玩家视角构造实体和合法候选，记录动作与引擎下标的映射。对手隐藏手牌、骰色、牌库顺序和后续标签不进策略输入。
- [新版策略](nextgen/policy.py) 使用 256 维、6 层、8 头 Transformer。冻结卡面文本向量与结构字段共同编码，结合有序目标和交叉注意力逐个候选打分。价值头和下一决策时对手公开手牌数为辅助输出。
- [历史](nextgen/history.py) 保存本方最近 32 次选择，从最近 16 条公开事件取对手动作，分别标记无记录、未观察到动作和局部缺失。
- [牌组池](arena/pool.py) 使用 4,332 副去重赛事牌组，支持留出卡牌和抽取历史策略快照。历史赛事版本与模拟规则版本不同。组牌参考见 [数据来源](NOTICE.md)。
- [旧版模型](legacy/model.py) 与 [新版实验](nextgen/) 分离。正式训练前应按整局拆分，并隔离留出卡牌及衍生定义。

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
