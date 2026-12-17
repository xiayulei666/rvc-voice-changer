# -*- coding: utf-8 -*-
"""变声引擎与模型池。

- `RvcEngine`：包一层 Applio 的 RVCRealtime，负责加载模型 + 处理块。
- `EnginePool`：全局只保留**一个**已加载模型，切换音色时把旧的卸掉
  （否则 GPU 显存和 FAISS 索引的 big_npy 会越占越多）。
"""
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


class PassthroughEngine:
    """直通引擎：不加载模型，麦克风直接送到输出。"""

    name = "直通（不加载模型）"

    def __init__(self, in_sr=16000):
        self.in_sr = in_sr
        self.out_sr = in_sr
        self.model_name = "passthrough"

    def process(self, x):
        return x


class RvcEngine:
    name = "RVC v2 (Applio, 本地 GPU)"

    def __init__(self, model_pth, index_path="", device="cuda", ctx_sec=0.3,
                 index_rate=0.75, pitch=0, f0_method="rmvpe", x_pad=0.1,
                 ola=False, ola_ctx_sec=0.08,
                 torch_threads=0, faiss_threads=0):
        from rvc_rt import RVCRealtime
        self.model_name = os.path.basename(model_pth)[:-4]
        self.pitch = int(pitch)
        t0 = time.time()
        # 2026-12-16：CPU 占用控制（详见 core/perf.py）。
        # 不限线程时 OpenMP 池主动自旋 → ≈9 个核常驻空转（CPU/墙钟 5.81×）；
        # 限到 torch=4 / faiss=2 后降到 1.48×，CPU 时间 −77%。
        # 只影响并行度，不改变任何数值结果。
        self._apply_thread_limits(torch_threads, faiss_threads)
        self.rt = RVCRealtime(
            model_pth, index_path, device=device, ctx_sec=ctx_sec,
            index_rate=index_rate, pitch=self.pitch, f0_method=f0_method,
            x_pad=x_pad, ola=ola, ola_ctx_sec=ola_ctx_sec,
        )
        self.load_ms = (time.time() - t0) * 1000
        self.in_sr = 16000
        self.out_sr = self.rt.tgt_sr

    @staticmethod
    def _apply_thread_limits(torch_threads: int, faiss_threads: int):
        try:
            from core import perf
            perf.apply()
        except Exception:
            pass
        try:
            import torch
            n = int(torch_threads or 0)
            if n > 0:
                torch.set_num_threads(n)
        except Exception:
            pass
        try:
            import faiss
            n = int(faiss_threads or 0)
            if n > 0:
                faiss.omp_set_num_threads(n)
        except Exception:
            pass

    def process(self, x):
        return self.rt.process(x)

    def set_pitch(self, pitch):
        """热改变调（不用重载模型）。"""
        self.pitch = int(pitch)
        self.rt.pitch = self.pitch

    def set_index_rate(self, rate):
        """热改索引比例（不用重载模型）。"""
        self.rt.index_rate = float(rate)

    def set_thread_limits(self, torch_threads=0, faiss_threads=0):
        """热改 CPU 线程上限（不用重载模型）。"""
        try:
            import torch
            n = int(torch_threads or 0)
            if n > 0:
                torch.set_num_threads(n)
        except Exception:
            pass
        try:
            import faiss
            n = int(faiss_threads or 0)
            if n > 0:
                faiss.omp_set_num_threads(n)
        except Exception:
            pass

    def stats(self):
        try:
            return self.rt.stats()
        except Exception:
            return {}


class EnginePool:
    """全局引擎池：同一时刻只有一个模型，换音色时热切换。"""

    def __init__(self, device="cuda"):
        self.device = device
        self._lock = threading.RLock()
        self._engine = None
        self._name = None
        self._index = ""

    # ---- 内部 ----
    def _release(self):
        if self._engine is None:
            return
        try:
            import torch
            self._engine = None
            torch.cuda.empty_cache()
        except Exception:
            self._engine = None

    # ---- 对外 ----
    @property
    def engine(self):
        with self._lock:
            return self._engine

    @property
    def current(self):
        with self._lock:
            return self._name

    def ensure(self, model_name, pitch=0, ctx_sec=0.3, index_rate=0.75, x_pad=0.1,
               ola=False, ola_ctx_sec=0.08, torch_threads=0, faiss_threads=0):
        """确保池里加载的是指定音色（不同则热切换）。返回 (是否重载, 耗时ms)。"""
        with self._lock:
            if self._engine is not None and self._name == model_name:
                self._engine.set_pitch(pitch)
                self._engine.set_index_rate(index_rate)
                self._engine.set_thread_limits(torch_threads, faiss_threads)
                return False, 0.0
            from core import models as models_mod
            pth, idx = models_mod.resolve(model_name)
            self._release()
            t0 = time.time()
            self._engine = RvcEngine(pth, idx, device=self.device,
                                     ctx_sec=ctx_sec, index_rate=index_rate,
                                     pitch=pitch, x_pad=x_pad,
                                     ola=ola, ola_ctx_sec=ola_ctx_sec,
                                     torch_threads=torch_threads,
                                     faiss_threads=faiss_threads)
            self._name = model_name
            self._index = idx
            return True, (time.time() - t0) * 1000

    def set_pitch(self, pitch):
        with self._lock:
            if self._engine is not None:
                self._engine.set_pitch(pitch)

    def set_index_rate(self, rate):
        """热改索引比例（不重载模型）。"""
        with self._lock:
            if self._engine is not None:
                self._engine.set_index_rate(rate)
