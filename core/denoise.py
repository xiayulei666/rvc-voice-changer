# -*- coding: utf-8 -*-
"""前端语音增强（降噪）：sherpa-onnx 的流式 GTCRN / DPDFNet。

放在 RVC 之前：把噪声压下去（同时也让噪声门判得准——停顿段电平掉到
-70/-100 dBFS，现有 -50 dBFS 的门就能关上）。

模型（models\\denoise\\ 下，来自 sherpa-onnx 的 speech-enhancement-models 发布）：
  · gtcrn  -> gtcrn_simple.onnx        16 kHz / hop 256 (16 ms) / 523 KB
  · dpdfnet-> dpdfnet2_48khz_hr.onnx   48 kHz / hop 480 (10 ms) / 10.6 MB

2026-12-17 实测（本机 CPU，单线程，流式 OnlineSpeechDenoiser）：
  · 算法延迟：DPDFNet 40 ms（4 帧前视，输出内容滞后输入 1920 样本 @48k）；
             GTCRN 16 ms（1 跳：第一帧先攒着，下一帧到了才吐第一帧）
  · 每 200 ms 块的成本：DPDFNet ≈ 59 ms；GTCRN ≈ 9 ms
  · 流式输出与离线整段输出一致（corr 0.9999+；DPDFNet 仅慢 40 ms）

2026-12-17 服务进程内补充：DPDFNet 48k 必须跑在性能核(P-core)上——钉 P 核 54–60 ms/块，
落到 E 核 145–168 ms/块（见 core/cpu_affinity.py；realtime.py 的 engine_worker 已每块 repin）。

2026-12-17 GPU 尝试（未采用，记录备查）：sherpa-onnx 官方 CUDA 轮子
（sherpa_onnx-1.13.8+cuda12.cudnn9-cp312-cp312-win_amd64.whl，解压在
models\\denoise\\wheels\\extract，未安装覆盖系统包；需把 torch\\lib 的 cublas/cudnn/cudart
加进 DLL 搜索路径）。provider="cuda" 确实走 GPU（ORT profile 全部节点
CUDAExecutionProvider，GPU util 70%），但**每 200ms 块 628 ms**（CPU 版 66 ms）且进程 CPU 时间
≈ 墙钟（同步等待自旋吃掉 1 核）：DPDFNet 流式每 10ms 帧 ~650 个小算子 + 动态 shape 回读
→ GPU 每次启动/同步开销主导。试过 enable_cuda_graph=1（provider="cuda:<cfg>"）：
sherpa 用 CPU tensor 调 run() 直接报 `OrtValue::Get IsTensor() was false`（CUDA Graph 需要
IOBinding 常驻设备缓冲）；TensorRT provider 在 sherpa 里只支持 online 模型（离线降噪会 exit）。
另测 48k 模型 int8 动态量化（onnxruntime.quantization.quantize_dynamic）：79.5 vs 74.1 ms/块
（无提速，corr 0.9878）。16k 版（dpdfnet2.onnx）35 ms/块 ≈ 48k 的一半（试听对照：
audio\\denoise_ab_20261217\\试听\\09/10_DPDFNet16k*.wav，与 48k corr 0.9966）。
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "denoise")

# kind -> (模型文件, 采样率, 实测算法延迟 ms)
MODELS = {
    "gtcrn": ("gtcrn_simple.onnx", 16000, 16.0),
    "dpdfnet": ("dpdfnet2_48khz_hr.onnx", 48000, 40.0),
}

_OFF_VALUES = ("", "off", "0", "none", "false", "no")


def is_enabled(kind) -> bool:
    return str(kind or "").strip().lower() not in _OFF_VALUES


class SpeechDenoiser:
    """流式降噪器：输入任意采样率的块 → 输出「模型采样率」的等长块（长度不变）。

    长度守则（和整条链的记账兼容）：
      · 每次 process(block, sr_in) 输出的样本数 = 重采样到模型采样率后的长度
        （200 ms @44.1k → 9600 @48k 或 3200 @16k），上游 to_eng 再转 16 k 进 RVC，
        总长度与不降噪时完全一致 → ring / 静音块 / OLA 的记账都不受影响。
      · 不足一帧的尾巴留在 _inbuf，等下一块凑满帧；对应的输出样本留到下次补齐
        （启动瞬间多出来的部分用 0 补，稳态下进出严格平衡）。
    """

    def __init__(self, kind="dpdfnet", model_dir=None, num_threads=1):
        import sherpa_onnx as so

        kind = str(kind or "").strip().lower()
        if kind not in MODELS:
            raise ValueError("未知的降噪模型: %r（可选 %s）" % (kind, "/".join(MODELS)))
        fname, sr, latency_ms = MODELS[kind]
        path = os.path.join(model_dir or MODEL_DIR, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError("降噪模型不存在: %s" % path)
        self.kind = kind
        self.sr = int(sr)
        self.latency_ms = float(latency_ms)
        self.model_path = path

        if kind == "gtcrn":
            mcfg = so.OfflineSpeechDenoiserModelConfig(
                gtcrn=so.OfflineSpeechDenoiserGtcrnModelConfig(model=path),
                num_threads=int(num_threads), provider="cpu", debug=False)
        else:
            mcfg = so.OfflineSpeechDenoiserModelConfig(
                dpdfnet=so.OfflineSpeechDenoiserDpdfNetModelConfig(model=path),
                num_threads=int(num_threads), provider="cpu", debug=False)
        ocfg = so.OnlineSpeechDenoiserConfig(model=mcfg)
        if not ocfg.validate():
            raise RuntimeError("降噪配置校验失败: %s" % kind)
        self._sd = so.OnlineSpeechDenoiser(ocfg)
        self.hop = int(self._sd.frame_shift_in_samples)
        self._resamplers = {}
        self._inbuf = np.zeros(0, dtype=np.float32)    # 不足一帧的输入尾巴
        self._outbuf = np.zeros(0, dtype=np.float32)   # 已产出、留给下一次输出的样本

    # ------------------------------------------------------------------
    def process(self, block, sr_in):
        from core.audio import make_resampler

        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return block
        key = int(sr_in)
        rs = self._resamplers.get(key)
        if rs is None:
            rs = make_resampler(key, self.sr)
            self._resamplers[key] = rs
        x = rs(block)

        if self._inbuf.size:
            buf = np.concatenate([self._inbuf, x])
        else:
            buf = x
        nf = buf.size // self.hop
        outs = []
        for i in range(nf):
            fr = buf[i * self.hop:(i + 1) * self.hop]
            r = self._sd.run(fr, self.sr)
            outs.append(np.asarray(r.samples, dtype=np.float32))
        self._inbuf = buf[nf * self.hop:].copy()
        if outs:
            y = np.concatenate(outs)
            self._outbuf = (np.concatenate([self._outbuf, y])
                            if self._outbuf.size else y)

        # 输出与输入 x 等长（保持整条链的长度记账）
        m = x.size
        if self._outbuf.size >= m:
            out = self._outbuf[:m].copy()
            self._outbuf = self._outbuf[m:].copy()
        else:
            out = np.concatenate([self._outbuf,
                                  np.zeros(m - self._outbuf.size, dtype=np.float32)])
            self._outbuf = np.zeros(0, dtype=np.float32)
        return out.astype(np.float32)

    def flush(self):
        """会话结束/排空：把内部帧状态冲出来（实时链路不停步，可不调）。"""
        try:
            r = self._sd.flush()
            s = getattr(r, "samples", None)
            if s is not None and len(s):
                self._outbuf = (np.concatenate([self._outbuf,
                                                np.asarray(s, dtype=np.float32)])
                                if self._outbuf.size else np.asarray(s, dtype=np.float32))
        except Exception:  # noqa: BLE001
            pass
        return self._outbuf

    def info(self):
        return {"name": self.kind, "sample_rate": self.sr, "hop": self.hop,
                "latency_ms": self.latency_ms,
                "model": os.path.basename(self.model_path)}
