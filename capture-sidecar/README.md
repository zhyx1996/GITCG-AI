# GCG 采集辅助程序

该目录是参考 GGScanner 整理的七圣召唤采集链路，只有命令行，没有 GUI。它监听 UDP 22101 和 22102，解密并解压游戏流量，只发布服务端下行的 21064 开局快照与 1527 增量消息。桌面服务会隐藏其控制台窗口。

## 构建

在 Windows 项目根目录使用 Rust 1.95：

```powershell
cargo build --manifest-path capture-sidecar/Cargo.toml --release
```

产物为 `capture-sidecar/target/release/gcg-capture-service.exe`。不要把 `target`、原始抓包、日志或账号数据提交到仓库。

## 独立运行

```powershell
.\capture-sidecar\target\release\gcg-capture-service.exe capture-sidecar/keys/gi.json runs/gcg-live/player-snapshots.jsonl
```

采集器必须先于游戏登录启动，并需要管理员权限访问 pktmon。它把状态原子写入同一目录的 `capture-status.json`，将玩家收到的已解码消息追加到 `player-snapshots.jsonl`。修改游戏或启动器可能触发重新登录，采集器必须在那之前运行。正常停止使用 Ctrl+C 或由 Python 服务创建 `STOP` 文件，让 pktmon 释放监听资源。

每次启动还会在同一目录创建独立的 `raw-<unix时间>-<进程号>.pcap`。原始 UDP 22101/22102 抓包帧在交给握手和七圣解码器之前直接写入该文件，并在每个完整的 Ethernet 帧后刷新。因而即使登录握手、会话密钥交换或上层协议解码失败，已经收到的网络帧仍可供 `pcap-replay` 离线分析，不必仅为了保留样本重新登录。状态文件的 `raw_pcap`、`raw_packets` 和 `raw_skipped` 会标明本次文件位置及写入数量。`raw_skipped` 是非 Ethernet 封装或当前无法写入统一 Ethernet PCAP 的包，不表示上层解码失败。

原始 PCAP 只保存在本机 `runs/` 忽略目录中，可能包含账号标识或会话内容。不要提交、上传或公开分享；需要排错时先在本地使用同版本固定密钥材料离线重放，再只导出已经确认可公开的最小字段。

## Python 后台服务

先用管理员 PowerShell 启动一次后台服务。之后它会在隐藏窗口运行采集器、状态 reducer 和模型输入投影，不需要保持 PowerShell 窗口打开：

```powershell
.\capture-sidecar\start-service.ps1
.\capture-sidecar\service-status.ps1
```

首次构建加 `-Build`。服务状态在 `runs/gcg-service/service.json` 与 `capture-status.json`，最新模型输入在 `latest.json`。停止：

```powershell
.\capture-sidecar\stop-service.ps1
```

底层需要管理员权限访问 pktmon。先启动服务，再启动或重新登录游戏。对手隐藏手牌身份和骰面不会被投影进模型输入。当前 reducer 仍把若干附属状态和加骰变化标为不完整，因此 `decision_ready` 保持 `false`，不能据此自动操作游戏。

## 来源与边界

七圣消息解码与实时接线是本项目在 `GGScanner` 提交 `d9a0baaf` 的抓包与传输实现基础上编写的本地适配，GGScanner `v2026.12.25`（`dde62008`）主线不含这部分 GCG 解码。字段固定到本项目发布的 `cmd_gcg_live.proto` 和 `cmd_gcg_pack.proto`，并与 Open-Shen 的固定版本协议定义核对。`v2026.12.25` 之后的 `7066353f` 是文档更新，没有新的 GCG 或传输修改。

`vendor/auto-artifactarium` 保留 MIT 许可，基于 GGScanner `v2026.12.25` 的登录与传输实现，补齐角色和背包的字段号与命令 ID，以及短批量读取；保留本项目已有的 Oodle 解压、握手重置、会话隔离和 GCG 下行发布。角色与背包读取只在这份共享库中补齐，不启用 GGScanner 的账号扫描流程。本项目只接受已核实的当前登录协议布局；身份与握手会一次性校验游戏 UID、retcode、key ID 和 RSA 种子字段。该布局仍可能在登录响应中使用 key ID 4 或 5，两者分别对应固定材料 `private_key_4.pem` 和 `private_key_5.pem`，不能把 key ID 4 当成旧游戏版本而删除。它不按游戏版本号限制，未来版本沿用同一布局仍可使用；旧布局没有回退。`keys/gi.json`、`vendor/auto-artifactarium/keys/private_key_4.pem` 与 `vendor/auto-artifactarium/keys/private_key_5.pem` 是上游仓库分发的静态协议材料，不是账号凭据或本次会话密钥，随本项目一起分发以便新克隆直接构建。`python capture-sidecar/verify-keys.py` 可以核对三份材料的 SHA-256；不要提交实时抓包、抓包日志、账号数据或动态会话密钥。sidecar 只消费本机已解密的客户端下行数据，不注入操作。

7.3 的生成定义并不给所有 GCG 字段恢复语义名。未确定语义的 `GCGMsgSkillResult`、`GCGMsgNoDamageSkillResult`、`GCGMsgTokenChange`、`GCGMsgUseLegend` 字段保留原名和原 wire 编号。`GCGMsgFieldUpdate` 与 `GCGPlayerField` 使用同一组混淆 GCGZone 字段名，当前样本已确认并同时输出角色、手牌、召唤物、支援和出战区语义别名，只更新消息中实际出现的区域。`UseLegend` 的布尔值及 `GCGMsgSkillResult` 中仍无确定语义的字段不用于推断公开手牌或资源。

本地依赖的 KCP 实现来自 `hashblen/mhy-kcp` 提交 `1acf4ba5`，属于 MIT 许可。rustCrypto、pktmon、protobuf、serde、tokio 等普通依赖由 `Cargo.lock` 锁定，构建后由 Cargo 统一管理。
