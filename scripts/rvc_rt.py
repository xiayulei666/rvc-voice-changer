#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RVC v2 实时引擎（本地 GPU）。

解决的两个问题：

1) 固定开销：Applio 的 Pipeline.pipeline() 每次调用都要
       faiss.read_index(file_index)          # 读 162MB 索引文件
       index.reconstruct_n(0, index.ntotal)  # 重建 150MB float32 数组
   实测合计 ~167ms，与音频长度无关 → 喂 100ms 和 500ms 耗时一样，
   RTF 必然 < 1。这里把索引缓存到进程级，只付一次。

2) 分块对齐：pipeline() 的输出与输入是 1:1 对齐（裁掉两侧各 t_pad 上下文），
   即 output[k] ↔ input[k / (tgt_sr/16000)]。所以「上下文 + 新块」一起喂进去，
   再取输出尾部对应新块的那一段即可。前提是 feed 长度每块一致。

用法（离线自测）:
  python rvc_rt.py <模型pth> <index> [输入wav] [输出wav] [块ms]
用法（库）:
  from rvc_rt import RVCRealtime
  rtc = RVCRealtime(model_pth, index_path)
  out = rtc.process(block_16k_float32)
"""
import os
import sys
import time

# 2026-12-16：CPU 占用控制。**必须在 import numpy / torch 之前**设置
# OMP_WAIT_POLICY / KMP_BLOCKTIME —— OpenMP 线程池默认主动自旋等待，
# 会让 torch(14 线程) / faiss(20 线程) / numpy 的池同时空转抢核：
# 实测 CPU/墙钟 5.81×（≈9 个核常驻），限线程后 1.48×，CPU 时间 −77%。
# 详见 core/perf.py 的完整说明（数值结果不受影响）。
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

# Applio 推理核心位置：相对本文件解析（<项目根>/applio_src），换路径 / 换机器不用改
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "applio_src")
if APP not in sys.path:
    sys.path.insert(0, APP)

_INDEX_CACHE = {}


class _CachedIndex:
    """FAISS 索引代理：search 走真索引，reconstruct_n 走缓存。

    pipeline() 内部每次调用都会：
        faiss.read_index(file_index)          # 112ms 读 162MB 文件
        index.reconstruct_n(0, index.ntotal)  # 55ms 重建 150MB float32 数组
    两者与音频长度无关 → 固定开销。代理把重建结果缓存下来。
    """

    def __init__(self, index, big_npy):
        self._index = index
        self._big_npy = big_npy

    def search(self, *a, **kw):
        return self._index.search(*a, **kw)

    def reconstruct_n(self, *a, **kw):
        return self._big_npy

    def __getattr__(self, item):
        return getattr(self._index, item)


def _cached_index(file_index):
    """缓存 FAISS 索引与 big_npy，避免 pipeline() 每次调用重读 162MB。"""
    key = os.path.abspath(file_index)
    if key not in _INDEX_CACHE:
        import faiss
        t0 = time.time()
        index = faiss.read_index(key)
        big_npy = index.reconstruct_n(0, index.ntotal)
        _INDEX_CACHE[key] = (_CachedIndex(index, big_npy), big_npy)
        print(f"[rvc_rt] FAISS 索引缓存建立: {(time.time()-t0)*1000:.0f} ms "
              f"({index.ntotal} 条)")
    return _INDEX_CACHE[key]


class RVCRealtime:
    """RVC v2 分块实时变声器。

    维护一个长度恒为 (ctx_samples + block_samples) 的滚动窗口：
      - 窗口前段是上一块留下的上下文（供 F0/特征提取参考）
      - 后段是新块
    每次 process() 把整个窗口喂给 pipeline，取输出尾部对应新块的部分返回。
    """

    def __init__(self, model_pth, index_path="", device="cuda", index_rate=0.75,
                 protect=0.5, f0_method="rmvpe", ctx_sec=0.3, x_pad=0.1,
                 block_sec=None, verbose=True, pitch=0,
                 ola=False, ola_ctx_sec=0.12):
        os.chdir(APP)
        from rvc.infer.infer import VoiceConverter
        from rvc.configs.config import inference_config

        self.index_rate = index_rate
        self.protect = protect
        self.f0_method = f0_method
        self.verbose = verbose
        self.ctx_sec = ctx_sec
        self.x_pad = x_pad
        # 变调（半音）。男声→女声必须升调，否则音色换了但音高还是男声的，
        # 听起来「不像女声」。-12 ~ +12。
        self.pitch = int(pitch)

        cfg = inference_config()
        cfg.device = device
        cfg.is_half = (device == "cuda")
        self.vc = VoiceConverter(cfg)
        self.vc.get_vc(os.path.abspath(model_pth), 0, None, "auto")
        if not self.vc.hubert_model:
            self.vc.load_hubert("contentvec")
        self.model = self.vc.hubert_model
        self.net_g = self.vc.net_g
        self.tgt_sr = self.vc.tgt_sr
        self.version = self.vc.version
        self.use_f0 = self.vc.use_f0
        self.device = cfg.device
        self.ratio = self.tgt_sr / 16000.0

        # x_pad 必须是整数秒语义 → 直接改 pipeline 实例的整数属性，
        # 否则 t_pad 会是 float，np.pad 报 "pad_width must be of integral type"
        t_pad = int(16000 * x_pad)
        self.vc.vc.t_pad = t_pad
        self.vc.vc.t_pad2 = 2 * t_pad
        self.vc.vc.t_pad_tgt = int(self.tgt_sr * x_pad)

        # 索引缓存：只在第一次付 167ms
        self.file_index = ""
        if index_path and os.path.exists(index_path):
            _cached_index(index_path)  # 建立缓存
            self.file_index = os.path.abspath(index_path)

        self.ctx_samples = int(16000 * ctx_sec)
        # OLA（overlap-add）：把「每块推理的硬拼接」化成「重叠区等功率交叉淡化」。
        # 2026-12-16 实测（离线，同一段平稳发音）：
        #   现状（取尾部）  200ms 栅格集中度 17.3×  边界台阶 0.114  台阶/块内瞬态 3.1×
        #   OLA              集中度  1.5×        边界台阶 0.030  比值 0.75×
        #   整段渲染基准    集中度  1.4×（最干净）
        # 代价：渲染左上下文必须 ≥ ola_ctx_sec → 输出整体滞后 ola_ctx_sec（默认 120 ms）。
        self.ola = bool(ola)
        self.ola_ctx_samples = int(16000 * ola_ctx_sec)
        self._prev_render = None
        self.hist = np.zeros(0, dtype=np.float32)
        self.times = []
        self.warm = False
        self._last_block = None

    # ---------- 内部 ----------
    def _pipeline_once(self, audio):
        """跑一次 pipeline，FAISS 索引走进程级缓存（含 reconstruct_n）。"""
        import faiss
        orig_read = faiss.read_index

        def fake_read(path):
            key = os.path.abspath(path)
            if key in _INDEX_CACHE:
                return _INDEX_CACHE[key][0]
            return orig_read(path)

        try:
            faiss.read_index = fake_read
            out = self.vc.vc.pipeline(
                model=self.model, net_g=self.net_g, sid=0, audio=audio,
                pitch=self.pitch, f0_method=self.f0_method, file_index=self.file_index,
                index_rate=self.index_rate, pitch_guidance=self.use_f0,
                volume_envelope=1.0, version=self.version, protect=self.protect,
                f0_autotune=False, f0_autotune_strength=1.0,
                proposed_pitch=False, proposed_pitch_threshold=155.0,
            )
        finally:
            faiss.read_index = orig_read
        return np.asarray(out, dtype=np.float32).reshape(-1)

    # ---------- 对外 ----------
    def process(self, block):
        """喂入一块 16k mono float32 音频，返回变声后的同长度块（tgt_sr 采样率）。"""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        n = len(block)
        n_new_out = int(n * self.ratio)

        # 渲染左上下文（OLA 用 C；普通模式用 ctx_samples）
        c_ctx = self.ola_ctx_samples if self.ola else self.ctx_samples

        # 滚动窗口：历史 + 新块
        self.hist = np.concatenate([self.hist, block]) if self.hist.size else block.copy()
        if self.hist.size < c_ctx + n:
            # 上下文还不够 → 输出静音，等窗口填满
            self._last_block = np.zeros(n_new_out, dtype=np.float32)
            return self._last_block

        feed = self.hist[-(c_ctx + n):].copy()
        # 只保留渲染上下文（下一块的左上下文 = 上一块新块的尾 c_ctx）
        self.hist = feed[-c_ctx:] if c_ctx > 0 else feed[:0]

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        out_full = self._pipeline_once(feed)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        self.times.append(dt)

        if len(out_full) < n_new_out:
            out = np.zeros(n_new_out, dtype=np.float32)
            self._prev_render = None
        elif self.ola and self._prev_render is not None and \
                len(out_full) > n_new_out and len(self._prev_render) > n_new_out:
            # ---- OLA：重叠 + 等功率交叉淡化 ----
            # out_full 覆盖 feed[0 : C+n-320]（40k 域），起点对齐 feed 起点
            # 相邻两次渲染重叠 R = C*ratio-320 个样本（同一段全局内容的两个版本）
            # 拼接处的硬台阶被化成渐变 → 台阶幅度从 ~0.11 降到 ~0.03
            R = len(out_full) - n_new_out
            prev_tail = self._prev_render[n_new_out:]
            cur_head = out_full[:R]
            m = min(len(prev_tail), len(cur_head))
            f = np.linspace(0.0, 1.0, m, dtype=np.float32)
            blend = (prev_tail[:m] * np.cos(f * np.pi / 2) ** 2
                     + cur_head[:m] * np.sin(f * np.pi / 2) ** 2).astype(np.float32)
            out = np.concatenate([blend, out_full[m:n_new_out]])
            if out.size < n_new_out:
                out = np.concatenate([out, np.zeros(n_new_out - out.size, np.float32)])
            elif out.size > n_new_out:
                out = out[:n_new_out]
        else:
            # 输出与输入 1:1 对齐 → 取尾部对应新块的部分
            out = out_full[-n_new_out:]

        self._prev_render = out_full

        if not self.warm:
            self.warm = True
            if self.verbose:
                print(f"[rvc_rt] 首块 {dt*1000:.0f} ms（含 CUDA 预热，稳态另算）")
        self._last_block = out.astype(np.float32)
        return self._last_block

    def stats(self):
        if not self.times:
            return {}
        arr = np.array(self.times)
        steady = arr[1:] if len(arr) > 1 else arr
        return {
            "n": len(arr),
            "first_ms": arr[0] * 1000,
            "avg_ms": float(np.mean(steady)) * 1000,
            "max_ms": float(np.max(steady)) * 1000,
        }


# ---------------- 离线自测入口 ----------------
def _self_test():
    import soundfile as sf

    model, index, src, dst = sys.argv[1:5]
    block_ms = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    ctx_sec = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
    pitch = int(sys.argv[7]) if len(sys.argv) > 7 else 0

    y, sr = sf.read(src, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)

    rtc = RVCRealtime(model, index, ctx_sec=ctx_sec, pitch=pitch)
    bs = int(16000 * block_ms / 1000)
    outs = []
    t_start = time.time()
    for i in range(0, len(y) - bs + 1, bs):
        outs.append(rtc.process(y[i:i + bs]))
    wall = time.time() - t_start
    out = np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)
    sf.write(dst, out, rtc.tgt_sr)
    st = rtc.stats()
    dur = len(y) / 16000
    avg = st.get("avg_ms", 1)
    print(f"\n=== RVC 实时链路自测 ===")
    print(f"  块大小        = {block_ms} ms   上下文 = {ctx_sec}s   变调 = {pitch:+d} 半音")
    print(f"  块数         = {len(outs)}")
    print(f"  首块         = {st.get('first_ms', 0):.1f} ms（含预热）")
    print(f"  稳态平均/块  = {avg:.2f} ms")
    print(f"  稳态最大/块  = {st.get('max_ms', 0):.2f} ms")
    print(f"  RTF          = {(block_ms/1000)/(avg/1000):.3f}")
    print(f"  端到端延迟   = {avg + block_ms:.1f} ms")
    print(f"  整段墙钟     = {wall:.2f}s / 音频 {dur:.2f}s")
    print(f"  输出         = {dst} ({len(out)} samples @ {rtc.tgt_sr}Hz)")


if __name__ == "__main__":
    _self_test()
