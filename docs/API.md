# 变声服务 HTTP API 文档

**服务**：本地 RVC v2 实时变声服务（FastAPI + Web UI「变声」）
**版本**：1.0.0　**端口**：14101　**Base URL**：`http://127.0.0.1:14101`
**代码位置**：`server\app.py`（全部接口都在这一个文件里）
**文档口径**：本文所有请求/响应示例与三套调用样例（PowerShell / curl.exe / Python）均已在**本机实跑通过**（2026-12-15，Windows 11 / PowerShell 5.1）。响应体里的数值是那几次实测的真实返回值。

---

## 0. 速览：一页表

| # | 方法 | 路径 | 作用 | 请求体 | 成功返回 |
|---|---|---|---|---|---|
| 1 | GET | `/api/health` | 服务存活、端口、已加载音色、实时会话状态 | 无 | JSON |
| 2 | GET | `/api/devices` | 全部音频设备（含 host API / 采样率 / 声道）+ 系统默认设备 | 无 | JSON |
| 3 | GET | `/api/models` | 可用音色列表（采样率、许可、来源、训练轮数） | 无 | JSON 数组 |
| 4 | GET | `/api/config` | 读当前配置 | 无 | JSON |
| 5 | POST | `/api/config` | 写配置（**只改音色/参数，不启动**） | JSON | JSON |
| 6 | POST | `/api/voice` | **换音色 / 变调**（热切换，不重启服务） | JSON | JSON |
| 7 | POST | `/api/realtime/start` | **开实时变声**（麦克风 → RVC → 输出设备） | JSON | JSON（状态字典） |
| 8 | POST | `/api/realtime/stop` | 停实时变声 | 无 | JSON（状态字典） |
| 9 | GET | `/api/realtime/status` | 实时运行统计 | 无 | JSON（状态字典） |
| 10 | POST | `/api/convert` | **文件变声**（上传音频 → 返回变声后的 wav） | multipart 或 form | `audio/wav` |
| 11 | POST | `/api/selftest` | 通路自检（麦克风电平 + 输出按实时速率消费） | JSON（可空） | JSON |

另有静态页：`GET /` = Web UI「变声」单页；`GET /docs` = Swagger（FastAPI 自动生成，交互式试调）；`GET /openapi.json` = OpenAPI 规范文件。

---

## 1. 启动与连接

```powershell
# 方式一：双击（自动开浏览器）
启动变声服务.bat

# 方式二：命令行
python server\app.py --port 14101 --open
```

| 启动参数 | 默认 | 说明 |
|---|---|---|
| `--port` | 14101 | 端口。**默认 14101**（建议在 14101~14150 段内取） |
| `--host` | 127.0.0.1 | 默认只监听本机。要局域网访问传 `0.0.0.0` |
| `--open` | 关 | 服务起来 2.5 秒后自动打开浏览器 |

**连接前提**：调用前服务必须已在运行。探活用 `GET /api/health`，返回 `ok:true` 即表示在线。
**鉴权**：无。任何能访问该端口的本机进程都能调用。
**编码**：请求与响应一律 `application/json; charset=utf-8`（`/api/convert` 的响应是二进制 wav）。

---

## 2. 通用约定

### 2.1 错误格式

所有业务错误返回 FastAPI 标准格式：

```json
{"detail": "错误说明"}
```

| HTTP | 什么时候出现 |
|---|---|
| 400 | 参数缺失（如 `/api/voice` 没给 `model`；`/api/convert` 既没文件也没 `path`） |
| 404 | 资源不存在（如音色名不存在；`path` 指向的文件不存在） |
| 500 | 运行期失败（模型加载失败、实时会话起不来、变声过程异常） |

### 2.2 「热切换」是什么意思

`/api/voice` 换音色**不重启服务**：模型池（`EnginePool`）同一时刻只保留一个已加载模型，换模型时释放旧的并调用 `torch.cuda.empty_cache()` 回收显存。实测首次加载 5.4 秒、已缓存的 0.9 秒；`index_rate`（索引比例）改动**不重载模型**，即时生效。

### 2.3 配置持久化

`/api/config`、`/api/voice`、`/api/realtime/start` 三者都会把结果写回 `voice_changer.conf`（`key=value` 明文）。服务下次启动自动读回。

---

## 3. 接口详解

### 3.1 `GET /api/health` —— 服务状态

**用途**：探活 + 看当前状态。返回体里的 `realtime` 就是实时会话的完整状态（见 §4）。

**实测响应**：

```json
{
  "ok": true,
  "name": "变声",
  "version": "1.0.0",
  "port": 14101,
  "model_loaded": "YalinYujie",
  "realtime": { "...": "见 §4 状态字典" },
  "default_endpoint": "SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `ok` | bool | 恒为 true（服务活着才会返回） |
| `name` | str | 服务名「变声」 |
| `version` | str | 服务版本 |
| `port` | int | 服务端口 |
| `model_loaded` | str\|null | **当前已加载到显存**的音色名（不是配置里的待用音色） |
| `realtime` | object | 实时会话状态字典（§4） |
| `default_endpoint` | str | Windows 默认播放端点的友好名（跨 host API 校验用） |

---

### 3.2 `GET /api/devices` —— 设备清单

**用途**：拿 `index` / `api` / `samplerate`，供 `/api/realtime/start` 选设备。

**实测响应（节选）**：

```json
{
  "devices": [
    {"index": 1, "name": "麦克风 (Web Camera)", "api": 0, "api_name": "MME",
     "max_input": 2, "max_output": 0, "samplerate": 44100},
    {"index": 65, "name": "SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)",
     "api": 2, "api_name": "WASAPI", "max_input": 0, "max_output": 2, "samplerate": 96000}
  ],
  "default_input": 1,
  "default_output": 65,
  "default_input_name": "麦克风 (Web Camera)",
  "default_output_name": "SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)"
}
```

| 字段 | 说明 |
|---|---|
| `devices[].index` | 设备索引，**填给 `input`/`output` 用** |
| `devices[].api` | host API 编号：`0`=MME、`1`=DirectSound、`2`=WASAPI、`3`=WDM-KS |
| `devices[].api_name` | host API 名字 |
| `devices[].max_input` / `max_output` | 最大输入/输出声道数（0 = 该条目不能收/不能放） |
| `devices[].samplerate` | 该条目默认采样率 |
| `default_input` / `default_output` | 系统默认输入/输出设备索引 |

**坑（务必知道）**：同一个物理声卡在列表里会**按 host API 重复出现**，采样率还不同（实测 SPDIF 输出：MME 条目 44100 / WASAPI 条目 96000）。不指定 API 会随机挑到不通的那条 → **输出端请固定 `output_api=2`（WASAPI，端点延迟 6.7ms；MME 是 192ms）**。
另外 PortAudio 的设备名会被截断（MME 下 `SPDIF 输出 (Sound Blaster X-Fi Su` vs WASAPI 下 `SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)`），**用 index 或名字前缀匹配，别做全名相等比较**。

---

### 3.3 `GET /api/models` —— 可用音色

**用途**：列出可切换的音色。响应是**数组**（不是对象）。

**实测响应（节选）**：

```json
[
  {"name": "dafeiyu", "pth": "C:\\AI\\voice-changer\\models\\rvc\\dafeiyu.pth",
   "index": "C:\\AI\\voice-changer\\models\\rvc\\dafeiyu.index",
   "size_pth": 55229202, "size_index": 161949619,
   "source": "HF YukiKaze1337/DaFeiYu_rvc_v2_40k", "license": "MIT",
   "license_note": "MIT 许可",
   "version": "v2", "sr": "40k", "info": "125epoch",
   "sample_rate": 40000, "use_f0": true},
  {"name": "TalkTalkAI", "license": "MIT", "sample_rate": 40000, "info": "130epoch", "...": "..."}
]
```

| 字段 | 说明 |
|---|---|
| `name` | **音色名，喂给 `/api/voice` 的 `model` 字段** |
| `pth` / `index` | 模型与 FAISS 索引的完整路径 |
| `size_pth` / `size_index` | 文件字节数 |
| `source` / `license` / `license_note` | 来源与许可（**`未声明` 的只供个人试听，别用于发布**） |
| `version` | RVC 版本（v2） |
| `sr` | 训练采样率档（40k / 48k） |
| `info` | 训练轮数 |
| `sample_rate` | 实际采样率数值（40000 / 48000） |
| `use_f0` | 是否启用音高（变调依赖它） |

**本机当前可用**：`dafeiyu`、`TalkTalkAI`、`Xuejie`、`YalinYujie`、`YunXi`。
**注意**：该接口有 **60 秒缓存**（读 checkpoint 头要 `torch.load` 整个 .pth，5 个模型约 10 秒，不能让 Web UI 首屏等）。新放进去的模型最多 60 秒后才出现。

---

### 3.4 `GET /api/config` —— 读配置

**实测响应**：

```json
{
  "model": "TalkTalkAI", "pitch": 12,
  "input": "麦克风 (Web Camera)",
  "output": "SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)",
  "api": 2, "input_api": 0, "output_api": 2,
  "block_ms": 150, "ctx": 0.1, "index_rate": 0.75, "gain": 1,
  "out_channels": 0, "out_rate": 0
}
```

### 3.5 `POST /api/config` —— 写配置

**请求体**：JSON，**只认下表的键**，多余的键静默忽略；**只改配置，不启动任何东西**。

**实测请求/响应**：

```bash
POST /api/config
{"model": "TalkTalkAI", "pitch": 12, "block_ms": 150}

→ 200 {"ok": true, "config": { ...全部配置项... }}
```

⚠️ 这条接口**不加载模型**：只写 `voice_changer.conf`。要立刻生效请走 `/api/voice`（会加载）或 `/api/realtime/start`（会加载并启动）。

### 配置项全表

| 键 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `model` | str | `TalkTalkAI` | 音色名（见 `/api/models`） |
| `pitch` | int | `12` | **变调半音数**，正=升调。男声→女声的关键参数（+12 时实测 F0 中位 232→386 Hz） |
| `input` | str | `default` | 输入设备名 / 名字子串 / `default`（系统默认麦克风） |
| `output` | str | `default` | 输出设备名 / 名字子串 / `default`（系统默认播放设备） |
| `api` | int | `2` | 通用 host API（0=MME 1=DirectSound 2=WASAPI 3=WDM-KS）；`output_api` 没给时用它 |
| `input_api` | int | `-1` | 输入端 host API，`-1` = 跟随设备自身 |
| `output_api` | int | `2` | 输出端 host API，**推荐 2（WASAPI）** |
| `block_ms` | int | `150` | 处理块长（毫秒）。**下限受推理耗时约束**（ctx=0.1 时推理 92~105 ms → 块至少 120 ms，甜点 150 ms） |
| `ctx` | float | `0.1` | 推理上下文长度（秒）。越小越快、越省显存 |
| `index_rate` | float | `0.75` | FAISS 索引特征比例 0~1。越高越贴近目标音色、也越容易出金属味 |
| `gain` | float | `1.0` | 输出增益。≠1 时自动做 tanh 限幅（`limited` 计数会 +1） |
| `out_channels` | int | `0` | 输出声道数覆盖，0 = 自动（Voicemeeter 类虚拟声卡自动用满原生声道，真实端点用 2） |
| `out_rate` | int | `0` | 输出采样率覆盖，0 = 用设备默认 |
| `noise_gate_dbfs` | float | `-99.0` | **噪声门限（=「灵敏度」）**：输入块电平（RMS→dBFS）低于它就**不送 RVC**，直接输出等长静音。`-99` = 关闭。**热生效**（不用重启会话、不重载模型） |
| `output2` | str | `""` | **第二路输出（tee）**：把同一份变声信号**额外**写到这个物理播放设备（耳机/音箱）。空 = 不开。改它要**重启实时会话**（副输出流是会话启动时打开的） |
| `output2_api` | int | `-1` | 第二路输出的 host API（`-1` = 跟随设备自身；Voicemeeter 类要用 0=MME） |

---

### 3.6 `POST /api/voice` —— 换音色 / 变调（热切换）

**请求体**（全部可选，除了 `model`）：

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `model` | str | 见下 | 音色名。**只改门限时可以不给**（给了会重载引擎，约 7 秒） |
| `pitch` | int | 当前配置的 pitch | 变调半音 |
| `index_rate` | float | 当前配置的 index_rate | 索引比例（改动**不重载**） |
| `noise_gate_dbfs` | float | 当前配置 | **噪声门限**（dBFS，`-99` = 关闭）。**热生效，不重载模型** |

**实测**：

```bash
POST /api/voice
{"model": "TalkTalkAI", "pitch": 12, "index_rate": 0.75}

→ 200 {"ok": true, "model": "TalkTalkAI", "pitch": 12, "index_rate": 0.75,
       "reloaded": true, "load_ms": 880.0, "wall_ms": 903.6}
```

| 响应字段 | 说明 |
|---|---|
| `reloaded` | 是否重新加载了模型（false = 同一模型复用） |
| `load_ms` | 模型加载耗时（毫秒）。实测首次 5.4 s / 已缓存 0.88 s |
| `wall_ms` | 整个请求墙钟耗时 |

**错误**：
- `400 {"detail": "缺少 model"}`
- `404 {"detail": "没有这个音色：no_such_model"}`
- `500 {"detail": "加载失败：..."}`

⚠️ 调用方要给足超时：**首次加载一个大索引模型实测要 11.6 秒**（`YunXi`，索引 628MB）；已缓存的 0.88 秒。**实时会话运行中调用它也能用**：模型池换引擎，下次处理块自然切到新音色。

---

### 3.7 `POST /api/realtime/start` —— 开实时变声

**请求体**：JSON，**键取自配置项全表**（§3.5 表），不传的用当前配置。请求体可为空（沿用现有配置）。

```bash
POST /api/realtime/start
{
  "model": "TalkTalkAI", "pitch": 12, "index_rate": 0.75,
  "input": "default", "input_api": -1,
  "output": "default", "output_api": 2,
  "block_ms": 150, "ctx": 0.1, "gain": 1.0
}
```

**返回**：状态字典（§4），实测：

```json
{
  "state": "running", "running": true, "error": "",
  "blocks": 0, "late": 0, "underrun": 0, "limited": 0,
  "avg_proc_ms": 0.0, "max_proc_ms": 0.0, "uptime": 0.0,
  "cfg": { ...本次生效的完整配置... },
  "devices": {
    "input":  {"index": 1,  "name": "麦克风 (Web Camera)", "api": 0, "sr": 44100},
    "output": {"index": 65, "name": "SPDIF 输出 (...)", "api": 2, "sr": 96000},
    "model": "TalkTalkAI", "engine_sr": 40000,
    "reloaded": true, "load_ms": 1200.9
  },
  "model_loaded": "TalkTalkAI"
}
```

**行为要点**：
- **幂等**：已经在跑时再调一次 = 先停旧的再起新的。
- **同步等待**：最多等 90 秒（大索引加载慢），期间轮询 `state`；起不来抛 500。
- 失败信息在 `error` 字段，形如 `RuntimeError: 输出设备打不开: ...`。
- 成功 = `state == "running"`。

**错误**：`500 {"detail": "RuntimeError: ..."}`

### 3.8 `POST /api/realtime/stop` —— 停实时变声

**请求体**：无。**返回**：停止后的状态字典（`state` 变为 `"stopped"`，`running` 变 false）。

### 3.9 `GET /api/realtime/status` —— 实时状态

**请求体**：无。**返回**：状态字典（§4）。**可以高频轮询**（UI 就是这么做的）。

---

### 3.10 `POST /api/convert` —— 文件变声

**两种用法**（二选一）：

| 用法 | 字段 |
|---|---|
| 上传文件 | `file` = 二进制（multipart/form-data） |
| 服务器本地路径 | `path` = 绝对路径字符串（form 或 multipart 均可） |

**其它可选字段**：`model`、`pitch`、`ctx`、`index_rate`。不传就用当前配置。

**实测（curl.exe）**：

```bash
curl.exe -X POST http://127.0.0.1:14101/api/convert \
  -F "file=@audio\test_zh.wav" \
  -F "model=TalkTalkAI" -F "pitch=12" \
  -o audio\web\out.wav
```

**响应**：`200`，`Content-Type: audio/wav`，`Content-Disposition: attachment; filename="voice_changed.wav"`，
外加一个 `X-Info` 响应头（JSON 编码）：

```
X-Info: {"duration": 21.9, "sample_rate": 16000, "file": "C:\\AI\\voice-changer\\audio\\web\\out_1797317592132.wav"}
```

| `X-Info` 字段 | 说明 |
|---|---|
| `duration` | 输出时长（秒） |
| `sample_rate` | 输出采样率（**与输入一致**，引擎内部会重采样再还原） |
| `file` | 产物在服务器上的完整路径 |

**副作用**：产物写到 `audio\web\out_<时间戳>.wav`，**只保留最近 3 份**，旧的自动删；上传的临时文件用完即删。

**错误**：
- `400 {"detail": "需要上传文件或给 path"}`
- `404 {"detail": "文件不存在：C:\\xxx.wav"}`
- `500 {"detail": "变声失败：..."}`

⚠️ **本机 PowerShell 5.1 没有 `Invoke-RestMethod -Form`**，上传文件请用 `curl.exe -F`（见 §7）。

---

### 3.11 `POST /api/selftest` —— 通路自检

**请求体**：JSON（可空）。可选 `input`、`output`、`api`（host API 编号）。

```bash
POST /api/selftest
{"input": "default", "output": "default", "api": 2}
```

**实测响应**：

```json
{"ok": true, "returncode": 0, "output": "……自检输出全文……", "hint": "链路通"}
```

| 字段 | 说明 |
|---|---|
| `ok` | 是否通过（= 子进程退出码 0） |
| `returncode` | 子进程退出码 |
| `output` | 自检输出全文（**失败时看这里**，含设备电平、实际消费速率等） |
| `hint` | 成功时「链路通」，失败时「没通过，看 output 里的说明」 |

⚠️ **自检会真的开麦克风和输出设备**，所以它被放在**子进程**里跑（同进程里自检 + 实时会互相抢 WASAPI 设备，报 `WdmSyncIoctl ... GLE = 0x490`）。子进程退出后设备彻底释放。
**超时**：120 秒，超时报 `500 {"detail": "自检超时"}`。

---

## 4. 实时状态字典（`/api/realtime/status`、`start`/`stop` 的返回体）

| 字段 | 类型 | 说明 |
|---|---|---|
| `state` | str | `stopped` / `running` / `error` |
| `running` | bool | 是否正在跑 |
| `error` | str | 失败原因（成功时为空串） |
| `blocks` | int | 已处理的音频块数 |
| `avg_proc_ms` | float | 最近 20 块的平均处理耗时（毫秒）。**实测稳态 78~85 ms/块** |
| `max_proc_ms` | float | 历史最大单块耗时（实测 428 ms = 首次预热） |
| `late` | int | 输入回调丢块数（麦克风来的数据比处理快时计数） |
| `underrun` | int | **输出欠载**次数（写给声卡时数据不够 → 会听到断裂）。**正常应恒为 0** |
| `limited` | int | 触发限幅次数（gain≠1 且峰值超 0.95） |
| `uptime` | float | 已运行秒数 |
| `started_at` | float | 启动时间戳（Unix 秒） |
| `model_loaded` | str | 池里已加载的音色名 |
| `cfg` | object | 本次会话生效的完整配置（§3.5 全表） |
| `devices` | object | 实际用到的设备与引擎信息（见下） |

### 噪声门限 / 第二路输出（2026-12-15 新增）

| 字段 | 类型 | 说明 |
|---|---|---|
| `noise_gate_dbfs` | float | 当前门限（dBFS），`-99` = 关闭 |
| `in_db` | float | 最近 10 块输入的平均电平（dBFS）。**定门限的参考值**：门限要设在它**之上 5~10 dB** |
| `gated` | int | 累计被门限挡掉的块数 |
| `out2_blocks` | int | 累计写到第二路（副输出）的块数。一直是 0 = 副输出没开或开不了 |

### `devices` 子字典

| 字段 | 说明 |
|---|---|
| `input` | `{index, name, api, sr}` —— 输入设备与采样率 |
| `output` | `{index, name, api, sr}` —— 输出设备与采样率 |
| `model` | 会话实际用的音色 |
| `engine_sr` | 引擎内部采样率（40k/48k 模型 → 40000/48000） |
| `reloaded` | 本次是否重新加载了模型 |
| `load_ms` | 加载耗时（毫秒） |

---

## 5. 完整调用样例

### 5.1 PowerShell（本机 5.1）

```powershell
# 探活
Invoke-RestMethod -Uri http://127.0.0.1:14101/api/health -Method Get

# 换音色 + 变调
Invoke-RestMethod -Uri http://127.0.0.1:14101/api/voice -Method Post `
  -ContentType 'application/json' -Body '{"model":"TalkTalkAI","pitch":12,"index_rate":0.75}'

# 开实时变声（系统默认麦克风 → WASAPI 直出）
Invoke-RestMethod -Uri http://127.0.0.1:14101/api/realtime/start -Method Post `
  -ContentType 'application/json' `
  -Body '{"input":"default","input_api":-1,"output":"default","output_api":2,"block_ms":150,"ctx":0.1}'

# 看状态
Invoke-RestMethod -Uri http://127.0.0.1:14101/api/realtime/status -Method Get

# 停
Invoke-RestMethod -Uri http://127.0.0.1:14101/api/realtime/stop -Method Post
```

### 5.2 curl.exe（文件上传必须用它）

> ⚠️ **PowerShell 5.1 传 JSON 的坑（实测踩过）**：`-d "{\"model\":\"X\"}"` 和 `-d '{"model":"X"}'` 都会被 PowerShell 剥掉内层双引号 → 服务端收不到合法 JSON → **HTTP 422 `json_invalid`**。
> **正确写法：单引号 + 反斜杠转义**，即 `-d '{\"model\":\"X\"}'`（单引号里反斜杠原样传给 curl，由 curl 还原成双引号）。
> 另一条稳妥路子：正文写进文件再 `-d "@body.json"`。

```bash
# 文件变声
curl.exe -X POST http://127.0.0.1:14101/api/convert \
  -F "file=@audio\test_zh.wav" \
  -F "model=TalkTalkAI" -F "pitch=12" \
  -o audio\web\out.wav

# 换音色（PowerShell 里照抄这一行，实测 HTTP 200）
curl.exe -X POST http://127.0.0.1:14101/api/voice \
  -H "Content-Type: application/json" \
  -d '{\"model\":\"YunXi\",\"pitch\":12}'

# 自检（实测 HTTP 200，output 里有麦克风电平与输出端点消费速率）
curl.exe -X POST http://127.0.0.1:14101/api/selftest \
  -H "Content-Type: application/json" -d '{\"api\":2}'

# 查状态
curl.exe http://127.0.0.1:14101/api/realtime/status
```

### 5.3 Python（客户端封装）

```python
import json, time, urllib.request

BASE = "http://127.0.0.1:14101"

def post(path, obj=None, timeout=120):
    data = json.dumps(obj or {}).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

# 1. 探活
assert get("/api/health")["ok"]

# 2. 换音色（给足超时：首次加载可能 5 秒+）
print(post("/api/voice", {"model": "TalkTalkAI", "pitch": 12, "index_rate": 0.75}))

# 3. 开实时
st = post("/api/realtime/start", {"input": "default", "input_api": -1,
                                  "output": "default", "output_api": 2,
                                  "block_ms": 150, "ctx": 0.1})
assert st["state"] == "running", st["error"]

# 4. 盯 10 秒统计
for _ in range(10):
    time.sleep(1)
    s = get("/api/realtime/status")
    print(f"块{s['blocks']} 每块{s['avg_proc_ms']:.1f}ms 欠载{s['underrun']}")

# 5. 停
print(post("/api/realtime/stop"))
```

### 5.4 Python 上传文件变声

```python
import uuid, urllib.request

boundary = uuid.uuid4().hex
body = b""
def field(name, value):
    global body
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
             f"{value}\r\n").encode("utf-8")

field("model", "TalkTalkAI")
field("pitch", "12")
wav = open(r"audio\test_zh.wav", "rb").read()
body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
         f"filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
body += wav + b"\r\n"
body += f"--{boundary}--\r\n".encode()

req = urllib.request.Request("http://127.0.0.1:14101/api/convert", data=body,
                             headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
with urllib.request.urlopen(req, timeout=300) as r:
    open(r"audio\web\out.wav", "wb").write(r.read())
```

---

## 6. 一条完整工作流（外部程序怎么用）

```
GET  /api/health            → 确认服务在线
GET  /api/models            → 选音色名
POST /api/voice             → 换音色（热切换，等 load_ms）
POST /api/realtime/start    → 开实时（等 state=running）
GET  /api/realtime/status   → 轮询统计（看 underrun 是否为 0）
POST /api/realtime/stop     → 停
POST /api/convert           → （可选）离线处理一个文件
```

---

## 7. 限制与注意事项

1. **没有流式 PCM 接口**。外部程序要实时音频只有两条路：(a) 让服务把声音送到某个输出设备，程序自己去采；(b) 用 `/api/convert` 拿整段 wav。**流式接口（WebSocket / 管道）目前没有** —— 需要的话得另加。
2. **`/api/convert` 是整段处理**，不是流式；长文件按 `block_ms` 切块逐块推理，耗时约等于实时倍速。
3. **实时会话独占设备**：同一进程/同一时刻只能有一个实时会话；`/api/realtime/start` 重复调 = 先停后起。
4. **`block_ms` 不能太小**：小于推理耗时会持续欠载（听到断断续续）。实测 ctx=0.1 时推理 92~105 ms → `block_ms` 至少 120，甜点 150。
5. **`index_rate` 太高**会有金属味；默认 0.75 是听感折中。
6. **`pitch` 是半音**，男声→典型女声约 +12；不传则沿用配置。
7. **设备名有同名多 API 条目**，优先用 `index`（`/api/devices` 拿）+ 显式 `input_api`/`output_api`。
8. **默认输出端是 WASAPI**（端点延迟 6.7ms）；若改走 MME，端点延迟约 192ms（本机实测）。
9. **端到端实测延迟约 222ms**（Voicemeeter 链路），视频聊天里嘴型会明显滞后。
10. **模型许可**：`TalkTalkAI`、`dafeiyu` 是 MIT；`YunXi`、`YalinYujie`、`Xuejie` **未声明许可，仅供个人试听**，别用于发布或商用。
11. **端口段**：默认 14101（14101~14150 段内自行选用），不要占别的程序常用端口。

---

## 8. 相关文件

| 文件 | 作用 |
|---|---|
| `server\app.py` | 全部接口实现（本文的源头） |
| `server\static\index.html` | Web UI「变声」 |
| `core\realtime.py` | 实时会话 + 文件变声 |
| `core\engines.py` | RVC 引擎 + 模型池（热切换、显存回收） |
| `core\devices.py` | 设备枚举/解析（host API、声道、名字截断坑） |
| `core\models.py` | 音色发现/元信息 |
| `scripts\test_server.py` | 服务端到端自测（八项） |
| `voice_changer.conf` | 配置文件（服务自动读写） |
| `docs\开发记录.md` | 开发记录（十一章，含全部踩坑与实测） |

---

*文档生成时间：2026-12-15　接口版本 1.0.0　端口 14101*
