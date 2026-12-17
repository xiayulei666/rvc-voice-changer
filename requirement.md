# requirement.md — 核心包缺的模型 & 怎么装（rvc-voice-changer）

本仓库是**核心包**（代码 + 文档 + 合成测试音），**不含模型权重**。本文件列出缺的每一个模型文件：
从哪下（官方地址 + 国内镜像）、放进哪个目录、多大、SHA-256 校验值、下载命令、装完怎么确认。

> 和 `requirements.txt` 分工：`requirements.txt` 是 **pip 依赖**（`install_env.bat` 一键装）；
> 本文件只管**模型权重**（体积大 / 有各自许可，不随仓库分发）。

## 0. 最小可用清单

| # | 文件 | 放到哪 | 必须？ | 来源 | 大小 |
|---|---|---|---|---|---|
| 1 | `contentvec/pytorch_model.bin` + `config.json` | `applio_src\rvc\models\embedders\contentvec\` | **必须** | [IAHispano/Applio](https://huggingface.co/IAHispano/Applio) | 378.3 MB + 1.4 KB |
| 2 | `rmvpe.pt` | `applio_src\rvc\models\predictors\` | **必须** | [IAHispano/Applio](https://huggingface.co/IAHispano/Applio) | 181.2 MB |
| 3 | 至少 1 个 RVC v2 音色：`<名字>.pth`（+ 同名 `.index`） | `models\rvc\`（或 `models\rvc\candidates\<名字>\`） | **必须** | 见 §2（HF 社区模型） | 55–630 MB / 个 |
| 4 | `dpdfnet2_48khz_hr.onnx` | `models\denoise\` | 可选（开 `denoise=dpdfnet` 才用） | [sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) | 10.6 MB |
| 5 | `gtcrn_simple.onnx` | `models\denoise\` | 可选（开 `denoise=gtcrn` 才用） | 同上 | 0.54 MB |
| 6 | `dpdfnet2.onnx`（16k 版） | `models\denoise\` | 可选 | 同上 | 10.2 MB |

**最小可用 = 第 1、2、3 项**（约 620 MB + 一个音色）。

---

## 1. Applio 预训练基座（必须）

Applio 推理核心（`applio_src\rvc\`）需要两个预训练件：**contentvec**（HuBERT 内容编码器）和 **RMVPE**（音高提取）。

### 1.1 contentvec（放在 embedder 目录，两份文件）

| 文件 | 放到 | 大小 | SHA-256 |
|---|---|---|---|
| `pytorch_model.bin` | `applio_src\rvc\models\embedders\contentvec\pytorch_model.bin` | 378,342,945 B | `d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e` |
| `config.json` | `applio_src\rvc\models\embedders\contentvec\config.json` | 1,388 B | `2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b` |

- 官方地址（Hugging Face）：
  - <https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/pytorch_model.bin>
  - <https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/config.json>
- 国内镜像（把 `huggingface.co` 换成 `hf-mirror.com`）：
  - <https://hf-mirror.com/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/pytorch_model.bin>
  - <https://hf-mirror.com/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/config.json>

> 缺了会怎样：Applio 的 `load_embedding()` 发现缺文件会**自动从 HF 下载**（需要联网）。
> 离线环境请按上表手动放好。仓库里已带 `config.json`（1.4 KB 纯文本，随源码带来，不用下），
> 所以只缺 `pytorch_model.bin` 时也会自动下载——但如果下了坏文件或缺网，就会卡在加载。
> 建议手动放好并用 SHA-256 对一遍。

### 1.2 RMVPE（必须，**不会自动下载**）

| 文件 | 放到 | 大小 | SHA-256 |
|---|---|---|---|
| `rmvpe.pt` | `applio_src\rvc\models\predictors\rmvpe.pt` | 181,184,272 B | `6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193` |

- 官方地址：<https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt>
- 国内镜像：<https://hf-mirror.com/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt>

> 缺了会怎样：实时引擎默认 `f0_method=rmvpe`，加载直接抛
> `FileNotFoundError: ... rvc\models\predictors\rmvpe.pt`。

**可选**（默认路径用不到）：
- `fcpe.pt` → `applio_src\rvc\models\predictors\fcpe.pt`（`https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/fcpe.pt`），只有把 f0_method 改成 `fcpe` 才需要。
- `crepe_tiny.onnx`（约 2 MB）只给 F0 可视化工具用，实时变声不需要。

---

## 2. RVC v2 音色模型（必须至少 1 个）

**格式**：RVC v2 的 `.pth`（checkpoint，含 `sr` / `f0` / 声音权重）+ 对应的 `.index`（FAISS 特征索引，可选但强烈建议——`index_rate` 越大越贴近目标音色）。

**放置**（两种都认，`core\models.py` 扫描）：

```
models\rvc\<名字>.pth   +  models\rvc\<名字>.index              ← 主目录
models\rvc\candidates\<名字>\<名字>.pth  +  <名字>.index        ← 候选子目录
```

`.pth` 里的采样率会自动识别（32k / 40k / 48k 都行）。

### 2.1 本仓库验证过的 5 个音色（可直接用）

| 名字 | 采样率 | `.pth` 大小 / SHA-256 | `.index` 大小 / SHA-256 | 来源 | 许可 |
|---|---|---|---|---|---|
| `dafeiyu` | 40 kHz | 55,229,202 B `eaa043e9…8c9935` | 161,949,619 B `01da84f7…b0058a7` | [YukiKaze1337/DaFeiYu_rvc_v2_40k](https://huggingface.co/YukiKaze1337/DaFeiYu_rvc_v2_40k) | **MIT** |
| `TalkTalkAI` | 40 kHz | 55,232,074 B `62612c85…52795` | 628,169,219 B `306e4424…179f83` | [kevinwang676/RVC-models](https://huggingface.co/kevinwang676/RVC-models)（`talktalk-girl.zip` 解压） | **MIT** |
| `Xuejie`（学姐） | 40 kHz | 55,224,197 B `2c0e6429…b0d33` | 130,595,219 B `50c2fc23…3fc8d` | [chaye741/RVC-Voice-Models](https://huggingface.co/chaye741/RVC-Voice-Models) | 未声明（仅个人试听） |
| `YalinYujie`（雅琳御姐） | 48 kHz | 57,581,999 B `c162802b…05541` | 202,482,419 B `e03bcab3…55ffd` | 同上（`weights\女声-雅琳御姐.pth` / `indices\女声-雅琳御姐.index`） | 未声明（仅个人试听） |
| `YunXi`（云希） | 48 kHz | 57,581,999 B `f16f88ac…3d33d0` | 353,433,219 B `03dd512b…120e` | [ykk648/rvc_models](https://huggingface.co/ykk648/rvc_models) | 未声明（仅个人试听） |

> **dafeiyu 的 `.index` 文件名不同**：HF 仓库里叫 `added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index`，
> 放进来时**改名为 `dafeiyu.index`**（和 `.pth` 同前缀程序才认）。
>
> **合规**：只有 `dafeiyu` / `TalkTalkAI` 有明确 MIT 声明；其余三个仓库没有授权声明，
> 仅供个人试听，**不要公开分发或商用**。换任何自有的或已获授权的音色也行（同样的放置规则）。

### 2.2 下载 dafeiyu（MIT，最省事）

```powershell
# 在解压后的项目根目录执行
New-Item -ItemType Directory -Force -Path models\rvc | Out-Null
curl.exe -L -o models\rvc\dafeiyu.pth   "https://huggingface.co/YukiKaze1337/DaFeiYu_rvc_v2_40k/resolve/main/dafeiyu.pth"
curl.exe -L -o models\rvc\dafeiyu.index "https://huggingface.co/YukiKaze1337/DaFeiYu_rvc_v2_40k/resolve/main/added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index"
# 需要代理时：curl.exe -x http://127.0.0.1:7897 -L -o ...
```

---

## 3. 降噪模型（可选）

只有把配置里的 `denoise` 改成 `dpdfnet` 或 `gtcrn` 才需要（默认 `off`）。来自 sherpa-onnx 的
[speech-enhancement-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) 发布：

| 文件 | 放到 | 大小 | SHA-256 | 用途 |
|---|---|---|---|---|
| `dpdfnet2_48khz_hr.onnx` | `models\denoise\dpdfnet2_48khz_hr.onnx` | 10,596,848 B | `0b399f8a58dc4d70d8cd97541f5c39869406145193b957d00a03b66070944928` | **推荐**：48 kHz / hop 480（10 ms）/ 算法延迟 40 ms |
| `gtcrn_simple.onnx` | `models\denoise\gtcrn_simple.onnx` | 535,638 B | `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534` | 轻量：16 kHz / hop 256（16 ms）/ 延迟 16 ms，约 9 ms/块 |
| `dpdfnet2.onnx` | `models\denoise\dpdfnet2.onnx` | 10,249,356 B | `ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9` | 16 kHz 版 DPDFNet（约 35 ms/块） |

```powershell
New-Item -ItemType Directory -Force -Path models\denoise | Out-Null
curl.exe -L -o models\denoise\dpdfnet2_48khz_hr.onnx "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2_48khz_hr.onnx"
curl.exe -L -o models\denoise\gtcrn_simple.onnx       "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
```

> 缺了会怎样：`denoise=off` 时完全不影响；开启后缺文件会抛 `FileNotFoundError: 降噪模型不存在`。

---

## 4. 一键下载（PowerShell，必须项 + 可选降噪）

在解压后的项目根目录执行（全自动建目录）：

```powershell
# 1) Applio 基座
curl.exe -L --create-dirs -o "applio_src\rvc\models\embedders\contentvec\pytorch_model.bin" `
  "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/pytorch_model.bin"
curl.exe -L --create-dirs -o "applio_src\rvc\models\embedders\contentvec\config.json" `
  "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec/config.json"
curl.exe -L --create-dirs -o "applio_src\rvc\models\predictors\rmvpe.pt" `
  "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/rmvpe.pt"

# 2) 一个 MIT 音色（dafeiyu）
curl.exe -L --create-dirs -o "models\rvc\dafeiyu.pth" `
  "https://huggingface.co/YukiKaze1337/DaFeiYu_rvc_v2_40k/resolve/main/dafeiyu.pth"
curl.exe -L --create-dirs -o "models\rvc\dafeiyu.index" `
  "https://huggingface.co/YukiKaze1337/DaFeiYu_rvc_v2_40k/resolve/main/added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index"

# 3) 可选：降噪模型
curl.exe -L --create-dirs -o "models\denoise\dpdfnet2_48khz_hr.onnx" `
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2_48khz_hr.onnx"
curl.exe -L --create-dirs -o "models\denoise\gtcrn_simple.onnx" `
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
```

国内把 `huggingface.co` 换成 `hf-mirror.com`；需要代理的给 `curl.exe` 加 `-x http://127.0.0.1:7897`。

---

## 5. 装完怎么确认

```powershell
.\.venv\Scripts\python.exe scripts\selfcheck.py
```

通过时会看到（样例，时间随机器变）：

```
[PASS] Applio contentvec 权重 — applio_src\rvc\models\embedders\contentvec\pytorch_model.bin · 360.8 MB
[PASS] Applio contentvec 配置 — applio_src\rvc\models\embedders\contentvec\config.json
[PASS] Applio RMVPE 音高模型 — applio_src\rvc\models\predictors\rmvpe.pt · 172.8 MB
[PASS] 至少一个 RVC 音色模型 — dafeiyu(40000Hz)
[PASS] RVC 引擎加载并推理 — dafeiyu 加载 3322 ms · 200ms 块稳态 48.7 ms/块（中位）· 输出 8000 样本
[PASS] 实时有余量（稳态 < 200ms/块） — RTF 4.11
...
=== 自检结果 ===
通过 9/9
```

缺什么时的典型表现：

| 缺哪样 | 表现 |
|---|---|
| `contentvec\pytorch_model.bin` | 引擎加载时尝试从 HF 自动下载；断网直接失败 |
| `predictors\rmvpe.pt` | `FileNotFoundError: ... predictors\rmvpe.pt` |
| `models\rvc\` 没有 `.pth` | `scripts\selfcheck.py` 报「至少一个 RVC 音色模型」FAIL；`/api/models` 返回空；启动实时变声报 `KeyError: 音色名` |
| `models\denoise\*.onnx` | 只有把 `denoise` 设为 `dpdfnet` / `gtcrn` 才报错；`off` 不受影响 |

---

## 6. 校验 SHA-256（可选）

```powershell
Get-FileHash -Algorithm SHA256 "applio_src\rvc\models\embedders\contentvec\pytorch_model.bin"
Get-FileHash -Algorithm SHA256 "applio_src\rvc\models\predictors\rmvpe.pt"
Get-FileHash -Algorithm SHA256 "models\rvc\dafeiyu.pth"
```

对不上说明下载不完整或被替换，重下即可。

---

## 7. 为什么不在仓库里 + 授权

- **体积**：基座 560 MB + 一个音色 200~800 MB，塞进 git 仓库会让 clone 变得极慢；所以走 Release 之外的「自行下载」。
- **授权**：`contentvec` / `rmvpe.pt` 来自 Applio（[IAHispano/Applio](https://huggingface.co/IAHispano/Applio)，MIT 代码许可，权重随其发布）；
  RVC 音色权重各有许可（见 §2.1），**本仓库不再分发**，使用前请阅读原仓库说明。
- 用声音做变声 / 配音 / 直播，请遵守当地法律法规：使用自己的声音或已获授权的音色；不要用于冒充或诈骗。
