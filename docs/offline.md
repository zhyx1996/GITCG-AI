# 离线强化学习

## 临场变招行为克隆对照

```powershell
python -m nextgen.expert_bc runs/awr01/best.pt runs/expert-bc01 runs/teacher-local-50 runs/expert144
python -m nextgen.evaluate runs/awr01/best.pt runs/expert-bc01/best.pt --out runs/expert-bc01/arena.json --seed 82310 --repeats 2
```

这是独立的监督学习实验，需要下文的 AWR01 和临场变招补采档案。只选有多个合法动作、来源为 expert 且方法以 deck/ 开头的行动阶段决策。全部策略参数参与训练，卡面文本向量沿用缓存。目标只有动作交叉熵，按无序牌组对划分，在验证损失连续三轮未改善时停止。共享编码器更新后，价值预测需要重新评估。

## AWR 基线

在仓库根目录运行，需要 CUDA、卡面向量缓存、初始权重和本地对局归档。输出目录必须尚未创建。

```powershell
python -m nextgen.offline runs/gpu500/best.pt runs/training-material/all-llm-dedup-20261221 ../GITCG-Bench-20261129/archives runs/awr01 --games 1024
python -m nextgen.evaluate runs/gpu500/best.pt runs/awr01/best.pt --out runs/awr01/arena.json --repeats 2 --seed 57310
```

通过 `--root` 指定对局根目录，默认使用 `runs`。程序读取其中的 `teacher-local-50`、`local-mix-100-r2`、`local-mix-smoke`，并扫描带报告的 LLM 竞技场记录。已在教师归档中出现的竞技场目录按来源名跳过。请将需要独立保留的评测数据放到扫描范围外。

7.2 数据按无序牌组对划分训练和验证。GITCG-Bench 4.0 按整局留出八分之一，每局至多抽取 12 个公开状态，只训练价值头。部分旧记录缺少中间动作，因此使用不折扣的终局回报，避免推断相邻状态。胜、平、负依次取 1、0.5、0。

冻结主干并缓存可见局面和候选动作的表示。先按二元交叉熵拟合价值头，以验证集 Brier 分数选择轮次。随后只用有多个合法选项的 LLM 教师决策和明确标为 `expert` 的 `deck/` 决策训练策略头。AWR 的权重为 `min(8, exp((终局回报 - 预测值) / 0.4))`，每批归一化，另加 0.5 倍初始策略到新策略的 KL 散度。胜负仅用作训练标签。

`best.pt` 按验证目标选取，含第 0 轮。终局回报受对手、牌序和后续决策影响，不能证明某一步最优。实战换边使用相同种子，模拟器仍可能独立洗牌。

## 临场变招补采与末两层对照

```powershell
python -m nextgen.local_data --expert-focus --pairs 72 --workers 6 --seed 91240 --out runs/expert144
python -m nextgen.offline runs/gpu500/best.pt runs/training-material/all-llm-dedup-20261221 ../GITCG-Bench-20261129/archives runs/awr02 --extra-local expert144 --paired
python -m nextgen.evaluate runs/awr01/best.pt runs/awr02/last2/best.pt --intermediate runs/awr02/heads/best.pt --out runs/awr02/arena.json --repeats 2 --seed 76340
```

补采轮换六套预设，分别安排临场变招跨卡组对战、对阵 DSTCG、镜像和对阵规则 Bot。离线训练按原来的无序牌组对重新划分，不使用补采文件里的顺序分组。

`--paired` 先训练一次价值头，再将权重复制给两组。两组使用相同的优势权重、初始策略和批次顺序。两组动作头学习率均为 5e-5，`last2` 同时以 8e-6 更新编码器末两层。价值分支保留这两层的冻结副本。评测结果中 `previous` 对应上一轮，`heads` 对应仅更新输出头，`selected` 对应解冻版。

## 策略恢复和动作平衡实验

可以从离线强化学习模型开始，冻结前四层，只更新后两层、动作交互模块和策略头。`--value-weight 0` 会关闭价值损失，避免价值梯度继续干扰动作策略。

```powershell
python -m nextgen.stages teacher runs/awr01/best.pt runs/next-policy-recovery-r1 `
  --data runs/training-material/all-llm-dedup-20261221 `
  --freeze-layers 4 --value-weight 0 --aux-weight .05 --lr 1e-5 --device cuda
```

`nextgen.balance` 使用同一牌组划分比较无加权、切人和调和加权、以及加入少量价值损失的三组模型。动作统计按验证集和实战结果共同判断，不能只看总体交叉熵。

经 `nextgen.mcp_archive` 整理的 MCP 对局可通过 `--mcp-archive` 显式加入离线价值学习。它们不会被当作动作模仿教师：

```powershell
python -m nextgen.offline runs/gpu500/best.pt runs/training-material/all-llm-dedup-20261221 `
  ../GITCG-Bench-20261129/archives runs/awr03 `
  --mcp-archive runs/training-material/mcp-28-20261221
```
