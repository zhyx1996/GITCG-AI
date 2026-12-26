# GITCG-AI 独立启动器

当前是 Windows 源码版。应用负责读取已解码对局、还原玩家视角、生成候选并运行 V2。BetterGI 是可选的显示端。脚本随项目分发，不要求订阅在线仓库。

## 本地试用

从项目根目录运行。需要项目 Python 虚拟环境、Node、Piovium 规则依赖、7.3 卡面缓存和 V2 权重。默认优先使用本地 Online-05 Last，缺少时回退到 Online-04 Last。

```powershell
.\七圣召唤AI.cmd check
.\七圣召唤AI.cmd local
```

check 只读检测 BetterGI 版本、进程、脚本、调度组和 HTTP 授权记录。优先查找正在运行的 BetterGI，随后检查同盘 Software 目录等常用位置。可用 --bettergi 指定安装目录或 BetterGI.exe，或设置当前终端的 BETTERGI_EXE。

local 模式不需要 BetterGI。默认只读取 runs/gcg-service/player-snapshots.jsonl 启动后追加的新对局，从第一条完整快照开始。可用 --source 指定已解码 JSONL，--checkpoint 指定本地权重。启动器不自行抓包或识别屏幕，未接入数据源时会等待。按 Ctrl+C 停止。

## 可选的 BetterGI 集成

只有显式运行 install 才会向 BetterGI 用户目录写入文件。先正常退出 BetterGI，然后按实际路径执行。

```powershell
.\七圣召唤AI.cmd install --bettergi "X:\BetterGI"
```

脚本安装到 User/JsScript/GITCGAdvisor，调度组为 User/ScriptGroup/七圣召唤AI.json。首次安装后在 BetterGI 调度器为这个脚本启用 JS HTTP 权限。启动器不会代替用户授权。更新脚本时重新运行 install，保留已有组配置，遇到同名冲突或本地修改时停止。更新后可能需要重新授权。

日常双击根目录的七圣召唤AI.cmd。模型加载后，若专用组和授权记录已就绪且 BetterGI 未运行，启动器调用 --startGroups 七圣召唤AI。已打开时请手动启动专用组。停止调度组后需单独关闭本地服务。启动器不会关闭游戏或 BetterGI。

## 接口与边界

本机 GET http://127.0.0.1:18763/advice 仅返回建议文字和 decision_ready=false。JS 每 500 毫秒读取一次，内容变化时写入 BetterGI 日志。跳号或不确定状态会暂停建议，20 秒无新数据时不再展示旧建议。候选可能不完整，不执行点击或自动打牌。

后续将输入源、模型服务和 BetterGI 执行端分开打包。启用执行前，需要对每个动作绑定对局、序号、来源、目标与费用，并在执行后对照新局势确认结果。过期、缺失或无法确认的动作必须停止执行。
