# 本地局面服务

从项目根目录执行，参数为已经解码的玩家视角 JSONL 文件。需要直接从客户端采集时，使用 [`capture-sidecar/README.md`](../capture-sidecar/README.md) 的一键入口，它会启动 Rust 采集 sidecar 和本地 reducer。

```powershell
.\.venv\Scripts\python.exe -m arena.gcg_service player-snapshots.jsonl
```

默认每 200 毫秒读取完整新行，原子替换 runs/gcg-service/latest.json。单次回放加 --once，另选输出加 --output。每个输出文件只运行一个实例。实时模式跳过已有内容，等待新快照。--once 从头回放。Ctrl+C 结束。无需 GUI、网络端口或系统服务注册。

开局快照重置状态，同局旧序号忽略。skipped_numbers 是序号空缺总数，不能据此确定丢包。解析异常后等待下一份快照。visible 按本方视角输出，winner 使用原始座位编号。状态仅用于检查，decision_ready 固定为 false。区域字段已经按当前 7.3 样本映射为角色区、手牌区、召唤物区、支援区和出战区，同时保留原始 wire 名称。附属状态、加骰、骰位和角色数值仍可能不完整。没有自动出牌或模拟器同步。此服务不包含网络采集、解密或账号处理。

## 画面对照

在动画结算完成后记下对应的 JSONL 行号（从 1 开始，可同时检查 seq 防止错位）。例如第 11 行画面显示第 1 回合且有 8 颗骰子时，checks.json 写成

```json
{"11":{"seq":9,"visible.state.round":1,"visible.self.0.features.dice_count":8}}
```

运行 `python -m arena.gcg_compare player-snapshots.jsonl checks.json`。数组索引从 0 开始。角色先比 card_id 再比 features.hp，手牌数量会影响己方角色下标。missing 表示字段缺失，mismatch 表示数值不符。参考值应独立读自画面。
