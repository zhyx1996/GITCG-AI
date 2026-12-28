# AI 对战视频

这套工具把一场 Piovium 无界面 AI 对战还原为原版出牌界面，并在右侧显示双方的整局战略、回合计划和当前行动目的。行动目的可交给本地 Drama3 Studio 兼容服务生成语音，再由脚本烧录字幕、混合音轨并编码为 1920×1080 的 MP4。

工具只生成视频素材。上架、投稿、账号和 Cookie 不在代码中处理。原始对局缓存、`spectator-private.json` 与全知回放只留在本地，不应提交；给 AI 的输入仍由现有对局层限制为当前行动方的可见信息。

## 准备

在仓库根目录使用项目已有的 Python 环境，并准备以下外部程序：

- Python 3.11 环境和 `requirements.txt`，用于 Piovium 对局、时间线和音频混音
- Node.js 20 或更新版本，以及 `film/package-lock.json` 固定的 Playwright 1.66.1
- `ffmpeg`、`ffprobe`
- 如需配音，一个运行中的 Drama3 Studio 兼容服务及其 `/api/` 接口
- 如需避免 Piovium 静态资源加载变慢，可准备本机 HTTP 代理

```powershell
Set-Location film
npm ci
npx playwright install chromium
Set-Location ..
```

浏览器可由 Playwright 管理。离线或已有浏览器时可给 `record.cjs` 传 `--browser <路径>`。代理通过 `--proxy <URL>` 临时传入，不写进仓库。访问 Piovium 静态资源需要代理时，`--proxy` 会同时用于页面资源请求。

## 生成一场双模型对战

两方先各自独立盲选卡组。被排除的卡组不会出现在预组列表中，双方使用剩余列表独立选择，互相看不到对方选择。模型编号必须与供应商响应中的 `model` 完全一致，以免路由悄然切换到别的模型。命令默认把返回的原始响应缓存在本次输出目录，便于复现和审计。

```powershell
python -m film.duel `
  --output runs/film/episode-03 `
  --endpoint http://127.0.0.1:3425/v1/chat/completions `
  --model-a openkodo/deepseek-v4.1-flash-1214 `
  --model-b deepseek/deepseek-flash `
  --name-a OpenKodo `
  --name-b DeepSeek `
  --exclude-deck moonbloom `
  --exclude-deck raiden `
  --reasoning-effort high
```

`--deck-a`、`--deck-b` 可显式指定双方卡组，适合可控实验。省略时由双方模型通过上述盲选流程选择。`--route direct` 不采用 HTTP 代理；远端 HTTPS 端点使用 `--route proxy` 并设置 `GITCG_TEACHER_KEY`。本地 Magpie 或兼容网关使用 loopback HTTP 端点即可。

每场的 `picks.json` 保存双方牌组与选牌理由，`game*/actions.jsonl` 保存每步合法动作、行动目的和规划，`game*/spectator-private.json` 是赛后全知观战的输入。后者不用于策略推理。

## 可选配音

不运行配音也能录制带字幕和计划面板的无声版本。需要配音时，在本地 TTS 服务启动后运行：

```powershell
python -m film.narration `
  --run runs/film/episode-03 `
  --speaker-a 爱农中文 `
  --speaker-b 搜幽灵中文
```

默认调用 `http://127.0.0.1:8879/api/`。服务地址不同时传 `--endpoint`。如使用自行录制的参考音频，传入 `--reference-a`、`--reference-b`，以及对应的转写 `--transcript-a`、`--transcript-b`。参考音频只保存在本地，不要提交第三方音色或个人录音。

配音并发数由 `--workers` 控制。工具保留字幕原文，只在送给 TTS 的文本前加入情绪提示并传导演绎方向。

## 还原画面并录制

先准备回放页面和本地依赖：

```powershell
python -m film.prepare `
  --run runs/film/episode-03 `
  --name A --name B `
  --model provider/model-a --model provider/model-b
```

`prepare` 从固定版本的 Piovium Web UI 提取 `ui.js`，在内存中适配观战入口和队列，然后写入本次输出目录。仓库不保存这份生成的第三方 JavaScript，因此更新依赖时需要先完成项目准备步骤。

正式录制：

```powershell
node film/record.cjs `
  --dir runs/film/episode-03 `
  --mode review `
  --proxy http://127.0.0.1:18808
```

`--mode preview` 只截取中段画面，`--mode ending` 检查最后动画与自制胜负卡，`--mode warm` 预先加载远程卡面和资源。正式模式使用 Chromium 屏幕捕获并保存每帧时间戳，不会录制鼠标、浏览器按钮或调试信息。原版结束黑遮罩在最后一动作动画结束前隐藏，随后才淡入“某方获胜”。

`record.cjs` 会把远端卡面缓存在 `runs/.../assets`。Piovium 原有技能结算、切人、投骰和行动动画由固定版本 Web UI 播放。

## 字幕、混音与编码

```powershell
python -m film.assemble --run runs/film/episode-03 --name review
```

输出为 `runs/film/episode-03/review.mp4`，同时生成 SRT、无损旁白 WAV 和 FFmpeg 帧时间表。添加自制配乐时可重复传入本地音频：

```powershell
python -m film.assemble `
  --run runs/film/episode-03 `
  --name review `
  --music path/to/track-1.flac `
  --music path/to/track-2.mp3 `
  --music-level -22 `
  --music-duck 6
```

音乐列表会循环铺满全片。每首曲目会裁掉两端的静音，并用 1 秒等功率交叉淡化连接首尾，重复时不会在曲末留下几秒空白。`--music-level` 是无人说话时背景音乐的目标 RMS 电平（dBFS），脚本会用平滑增益把原曲的轻重段落拉到接近的响度，避免前奏和间奏静得听不见。`--music-duck` 是旁白出现时再降低的分贝数，默认 `6`，即人声期间音乐约在 −28 dBFS。两项均可按素材试听后调整。音乐使用权由使用者自行确认，仓库不分发音乐或字体。

## 文件边界

- `duel.py` 只调用 OpenAI Chat Completions 风格接口并运行 Piovium 对局。
- `narration.py` 只负责字幕对应文本的可选配音。
- `prepare.py` 把赛后记录变成浏览器可播放的时间线。
- `render.html` 和 `record.cjs` 负责计划面板、字幕、原版棋盘和逐帧时间戳。
- `assemble.py` 负责声像处理、SRT 与最终编码。

这些模块都不修改 Piovium 上游仓库，也不会把本机路径、账号信息或凭据写进仓库。
