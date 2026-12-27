# GITCG-AI 独立启动器

当前是 Windows 源码版。应用负责读取已解码对局、还原玩家视角、生成候选并运行 V2。BetterGI 是可选的显示端。脚本随项目分发，不要求订阅在线仓库。

## 本地试用

从项目根目录运行。需要项目 Python 虚拟环境、Node、Piovium 规则依赖、7.3 卡面缓存和 V2 权重。默认与 MCP 共用权重，依次查找卡维专项第二轮、卡维专项第一轮、Online-05 和 Online-04 的 Last。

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

## 单局执行（实验功能）

默认仍只显示建议。先在游戏外启动已有的玩家视角数据源，再在项目根目录运行：

```powershell
.\七圣召唤AI.cmd start --execute-pve
```

仅用于手动进入的 NPC 测试局。开关表示使用者主动选择该模式，程序不会识别匹配类型。请勿进入玩家匹配。仅支持中文界面、16:9、1920×1080 逻辑坐标，操作期间保持窗口前台，不混用手动操作。停止 BetterGI 调度组即可中止脚本，再在建议服务窗口按 Ctrl+C。切勿同时启动多个执行端。

- GET /advice 返回文字。显式执行时额外返回一次性指令，JS 经同一地址 POST 认领。decision_ready 始终为 false，表示候选集尚未保证完整。
- 仅跟随启动后追加的新快照。等待稳定 1.8 秒，指令过期、序号变化、重复领取会阻止点击。技能结束、出战角色变化、牌离手、回合结束事件或准备阶段切换用于确认。牌离手本身不能证明目标和支付完全正确。
- 默认不换起手牌、不重投。优先莫娜出战。支持普通技能、切换、阵亡换人、手牌拖动、选择角色/召唤/支援目标、调和、结束回合。卡维发现仅尝试 OCR 识别蔓生，其他发现选项需人工处理。支付和调和用游戏默认选骰，可能与建议不同。
- 非标准技能布局、目标区域坐标、中文按钮识别以及确认次数尚未实机验证。未确认不重复执行。缺失消息或规则告警可能暂停建议，执行超时直接退出。当前只跑一次对局，不负责进入下一局。
