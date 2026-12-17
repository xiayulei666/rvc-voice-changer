# rvc-voice-changer

本地 **RVC v2 实时变声**（Windows + NVIDIA GPU；全部本地推理，**不连任何云端 API**）。
一个核心提供两种用法：**HTTP API + Web 控制台（14101 端口）** 与 **命令行实时变声器**，
支持音色热切换、变调、前端降噪、文件变声与实时状态统计。

![变声控制台](docs/webui.png)

> 这是「变脸变声 [face-swap-voice-changer](https://github.com/xiayulei666/face-swap-voice-changer)」项目的**变声核心包**；
> 换脸部分见 [live-faceswap-core](https://github.com/xiayulei666/live-faceswap-core)，两者合并后的整合版见主仓库。
> 仓库里是**核心包**（代码 + 文档 + 合成测试音），**不含模型权重**——按 [requirement.md](requirement.md) 自己放。

---

## 亮点

- **实时 RVC v2**：Applio 推理核心跑在本机 CUDA 上，200 ms 一块；完整链路**实测端到端 222 ms**（麦克风 → Voicemeeter Out B1，脉冲互相关法）。
- **低延迟档**：WASAPI 直出（端点延迟 **6.7 ms**，MME 是 192 ms）+ 150 ms 块 + 0.1 s 上下文 → 稳态 **78–85 ms/块**，端到端约 **240 ms**，输出欠载 **0 次**。
- **变调真的生效**：`pitch` 接进推理管线（+12 半音：F0 中位 232 Hz → **386 Hz**）——音色 + 音高一起换，男声→女声才成立。
- **音色热切换**：服务内换模型约 **5.4 s**，不重启进程；`pitch` / `index_rate` / 噪声门限热生效不用重载。
- **前端降噪（可选）**：sherpa-onnx 流式 **DPDFNet 48 kHz**（算法延迟 40 ms，约 59 ms/200 ms 块，钉在 CPU 性能核）或 **GTCRN 16 kHz**（16 ms，约 9 ms/块）；降噪后再进 RVC，噪声门判得更准。
- **去「哒哒哒」**：OLA（重叠区等功率交叉淡化）把每块推理的硬接缝抹平（离线实测边界台阶 0.109 → 0.025）；`x_pad=0.8` 把模型边缘效应推离取窗。
- **省 CPU**：限制 torch / faiss 线程上限 + 实时线程钉 P 核 → CPU/墙钟从 **5.81× 降到 1.48×**（CPU 时间 −77%，墙钟还略快）。
- **工程化踩坑全部落成代码**：FAISS 索引缓存（每次调用重读 167 ms → 只付一次）、分块对齐、重采样样本账、块级阻塞写（回调模式会把信号切成碎片）、host API 显式指定——详见 [docs/开发记录.md](docs/开发记录.md)。
- **HTTP API + Web UI**：11 组接口（健康、设备、音色、配置、换音色、实时启停/状态、文件变声、自检），Swagger 在 `/docs`，独立文档 [docs/API.md](docs/API.md)；Web 控制台三栏（音色 / 实时变声 / 文件变声）。
- **零配置默认值**：没有 `voice_changer.conf` 也能跑（自动建默认配置）；`requirements.txt` + `install_env.bat` + `scripts/selfcheck.py` 一键建环境并自检。

## 这是什么

```
麦克风 (44.1 kHz)
   │
   ├─[可选] 前端降噪  sherpa-onnx OnlineSpeechDenoiser（DPDFNet 48k / GTCRN 16k，流式）
   │
   ▼ 重采样 16 kHz → 200 ms 一块
RVC v2 引擎（Applio 核心，本地 CUDA）
   ├─ RMVPE 音高提取 → 变调（pitch 半音）
   ├─ contentvec 内容编码 → HuBERT 特征
   ├─ FAISS 索引检索（index_rate，索引缓存只读一次）
   ├─ 合成器 + HiFi-GAN 声码器 → 目标采样率（32k / 40k / 48k）
   └─ OLA 重叠区交叉淡化（去掉块边界接缝）
   │
   ▼ 重采样回 44.1 kHz
输出：Voicemeeter Input (MME) ──► Voicemeeter Out B1  ◄── 聊天软件里把麦克风选这个
      或 系统默认播放设备（戴耳机自己听）
```

- **服务入口**：`server/app.py`（FastAPI，默认 `http://127.0.0.1:14101/`，Web UI 同端口，Swagger `/docs`）
- **命令行入口**：`scripts/voice_changer_rt.py`（`启动实时变声器.bat` 菜单 1–7）
- **实时引擎**：`scripts/rvc_rt.py` · **模块核心**：`core/`（audio / devices / models / engines / realtime / denoise / gate / perf / cpu_affinity）

## 实测数据

本机：Windows 11 / i5-13600 / RTX 5070 Ti 16GB / Python 3.12 / torch 2.11.0+cu128。

| 项目 | 实测 | 条件 |
|---|---|---|
| 端到端延迟（变声器 + 声卡） | **222 ms** | 麦克风 → Voicemeeter Input → Voicemeeter Out B1 录回，脉冲互相关 |
| 低延迟档稳态 | **78–85 ms/块**、欠载 0 | WASAPI 输出、150 ms 块、0.1 s 上下文、200 ms 块基准 |
| 200 ms 块稳态 | ~85–105 ms/块（RTF 1.8–2.3） | ctx 0.1–0.3；`scripts/rvc_rt_scan.py` 扫描表见开发记录 |
| 端点缓冲（Windows） | **MME 192 ms** vs **WASAPI 6.7 ms** | `scripts/measure_out_latency.py`（DAC 时间戳法） |
| 变调 +12 半音 | F0 中位 232 → **386 Hz** | RMVPE 提取，男声输入 |
| 音色热切换 | 约 **5.4 s**（不重启服务） | `POST /api/voice` |
| 前端降噪 DPDFNet 48k | 约 59 ms / 200 ms 块（P 核 54–60） | 单线程 CPU；GTCRN 约 9 ms/块 |
| CPU 占用（限线程后） | CPU/墙钟 5.81× → **1.48×**（CPU 时间 −77%） | torch=4 / faiss=2 线程 |

> 音色好坏的最终标准是耳朵；上表只是工程指标（耗时、欠载、F0）。

## 快速开始

**系统要求**：Windows 10 / 11 x64 · NVIDIA 显卡（CUDA 12，显存 ≥ 8 GB 推荐）· Python 3.12 x64 ·
Voicemeeter（可选，给聊天软件用「虚拟麦克风」模式时需要）· 耳机（自己听模式用，外放会啸叫）。

1. **取代码**：下载 Releases 里的 `rvc-voice-changer-core_*.zip` 解压（路径别带中文和空格），或者直接 `git clone` 这个仓库（内容一致）。
2. **放模型**：核心包**不含模型**——按 [requirement.md](requirement.md) 放 3 样东西：
   Applio 的 `contentvec`（`pytorch_model.bin` + `config.json`）、`rmvpe.pt`、以及至少一个 RVC v2 音色（`models\rvc\<名字>.pth` [+ `.index`]）。
3. **装依赖**（建 venv → CUDA 版 torch → 其余依赖 → 自检，一条命令）：

   ```powershell
   .\install_env.bat                          # 不走代理
   .\install_env.bat http://127.0.0.1:7897    # 需要代理时
   ```

   > `torch` / `torchaudio` 必须是 **cu128 GPU 版**（PyPI 默认是 `+cpu` 版，实时推理会慢到欠载）。
   > `install_env.bat` 已用 `--index-url .../cu128 --force-reinstall --no-deps` 处理；
   > 依赖清单在 [requirements.txt](requirements.txt)（torch 不在里面，单独装 GPU 版）。
4. **自检**：

   ```powershell
   .\.venv\Scripts\python.exe scripts\selfcheck.py
   ```

   看到 `[PASS] CUDA 可用（GPU 版 torch）`、`[PASS] RVC 引擎加载并推理`、`[PASS] 实时有余量` 才算过。
5. **启动**（二选一）：
   - **Web 服务 + API**：双击 `启动变声服务.bat`（或 `.\.venv\Scripts\python.exe server\app.py --port 14101 --open`）→ 浏览器 <http://127.0.0.1:14101/> ·
     API 文档 <http://127.0.0.1:14101/docs> · 接口说明 [docs/API.md](docs/API.md)
   - **命令行实时变声**：双击 `启动实时变声器.bat` →
     `1` Voicemeeter 虚拟麦克风 ｜ `2` 系统默认设备 ｜ `3` 低延迟（WASAPI + 150 ms）｜ `4` 选音色 / 变调 ｜ `5` 通路自检 ｜ `6` 默认模式自检 ｜ `7` 列出设备与音色

> **启动预热**：首次加载模型 15–25 秒、CUDA 预热 2–5 秒，这期间会丢几块；等状态行出现稳态再开口。

## 两种用法细节

### A. Web 服务 + HTTP API（14101）

- 只监听 `127.0.0.1`（要局域网访问传 `--host 0.0.0.0`）。
- Web UI 三栏：**音色**（列表 + 许可/采样率标签 + 变调 / 索引比例滑块）｜ **实时变声**（输入/输出设备下拉直接标出接口与采样率、块大小、增益、开始/停止/自检、每块耗时 / 欠载 / 丢弃块 / 已运行秒数、日志）｜ **文件变声**（上传 → 变声 → 播放/下载）。
- 主要接口：

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/api/health` | 服务状态、端口、当前音色、实时会话状态 |
| GET | `/api/devices` | 全部音频设备（含 host API / 采样率 / 声道）+ 系统默认设备 |
| GET | `/api/models` | 可用音色（采样率、许可、来源） |
| GET/POST | `/api/config` | 读/写配置（存回 `voice_changer.conf`） |
| POST | `/api/voice` | 换模型 `{model, pitch, index_rate}` → 热切换 |
| POST | `/api/realtime/start` · `/stop` · GET `/status` | 开/停实时变声、看运行状态 |
| POST | `/api/convert` | 文件变声（上传音频 → 返回 wav） |
| POST | `/api/selftest` | 通路自检（子进程跑，不占设备） |

完整 11 组接口的请求 / 响应、字段表、错误码与三种调用样例 → [docs/API.md](docs/API.md)。

### B. 命令行实时变声器

```
scripts\voice_changer_rt.py  --engine rvc --input default --output default --api 2 --block-ms 150 --ctx 0.1
scripts\pick_voice.py        # 选音色 / 变调（写 voice_changer.conf，菜单 1/2/3 启动时自动读）
```

聊天软件用法：先开 **Voicemeeter** → 菜单 `1` → 聊天软件（微信 / QQ / Discord / OBS…）的**麦克风**选 `Voicemeeter Out B1`。
自己听：菜单 `2` / `3`，戴耳机。详细参数与踩坑见 [docs/开发记录.md](docs/开发记录.md)。

## 目录结构

```
├── README.md               本文件
├── requirement.md          ★ 核心包缺的模型：从哪下载、放哪、怎么校验
├── requirements.txt        Python 依赖（torch 不在里面，单独装 CUDA 版）
├── install_env.bat         一键建 venv + 装 cu128 torch + requirements + 自检
├── 启动变声服务.bat         双击：Web UI + HTTP API（14101）
├── 启动实时变声器.bat       双击：命令行变声器（菜单 1–7）
├── core/                   模块化核心（audio / devices / models / engines / realtime / denoise / gate / perf / cpu_affinity）
├── server/
│   ├── app.py              FastAPI 应用（全部 API + 静态页托管）
│   └── static/index.html   Web UI「变声」（单页，无构建步骤）
├── scripts/
│   ├── voice_changer_rt.py 命令行实时变声器主体
│   ├── rvc_rt.py           RVC 实时引擎（索引缓存 + 分块对齐 + OLA）
│   ├── rvc_rt_scan.py      参数扫描（块大小 × 上下文）
│   ├── pick_voice.py       选音色 / 变调 → voice_changer.conf
│   ├── rvc_offline.py      离线文件变声（CLI）
│   ├── selfcheck.py        环境 / 模型 / 引擎自检
│   └── …                   设备/延迟/验收/对比等工具脚本（见 docs/开发记录.md）
├── applio_src/             Applio 推理核心源码（rvc/，MIT）——**不含权重**
├── audio/test_zh.wav       合成测试音（Windows SAPI 生成，22 s）
├── tests/test_gate.py      噪声门单元测试
├── docs/
│   ├── API.md              接口文档（11 组接口 + 状态表 + 配置表 + 错误码）
│   ├── 开发记录.md          开发记录：跑法、踩坑、参数扫描、验收数据
│   └── webui.png           Web 控制台截图
└── models/                 ← 不在仓库里（按 requirement.md 自己放）
```

## 工程要点（浓缩版，长版在 [docs/开发记录.md](docs/开发记录.md)）

- **实时化的关键不是算力，而是固定开销**：`Pipeline.pipeline()` 每次调用都重读 FAISS 索引并重建 `big_npy`（合计约 167 ms）→ 用代理类缓存后 250 ms/块 → ~120 ms/块。
- **块对齐**：「上下文 + 新块」整窗喂进去，取输出尾部对应新块的那段；重采样器整块进整块出（样本账守恒）。
- **输出用块级阻塞写**：sounddevice 回调每 1024 帧要一次，引擎 200 ms 才产一块 → 回调必然取空填空，信号被切成碎片；改阻塞写后欠载 0。
- **host API 必须显式指定**：同名设备在 MME / DirectSound / WDM-KS 下各有一条，只有 MME 的 `Voicemeeter Input` 在本机通。
- **降噪要钉 P 核**：DPDFNet 48k 在 P 核 54–60 ms/块、掉到 E 核 145–168 ms/块；`core/cpu_affinity.py` 每块重新钉。
- **GPU 降噪实测不划算**：sherpa-onnx CUDA provider 每 200 ms 块 628 ms（CPU 66 ms）——已记录在案，未采用。

## 合规与授权

- 变声请遵守当地法律法规：**使用自己的声音或已获书面授权的音色**；不要用于冒充、诈骗或误导他人。
  中国境内还须遵守《人工智能生成合成内容标识办法》（2025-09-01 施行）等对 AI 生成内容标识的要求。
- RVC 音色模型权重各有许可（见 [requirement.md](requirement.md) §2.1）；**模型权重不在本仓库内、也不随仓库再分发**，版权归各自发布者，使用前请阅读其原始授权。
- 推理核心来自 [Applio](https://github.com/IAHispano/Applio)（MIT，见 `applio_src/LICENSE` 与 `applio_src/TERMS_OF_USE.md`）；降噪模型来自 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 发布。

## 致谢

- [Applio](https://github.com/IAHispano/Applio) —— RVC v2 推理核心（`applio_src/`）
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) —— 流式降噪（DPDFNet / GTCRN）
- [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) —— RVC 算法与社区模型格式

## License

代码以 [MIT License](LICENSE) 开源（`applio_src/` 保留其原有 MIT 许可）；模型权重不在此许可范围内（见上「合规与授权」）。
