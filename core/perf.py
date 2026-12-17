# -*- coding: utf-8 -*-
"""CPU 占用控制：把 OpenMP 线程池从「主动自旋」改成「干活才起线程」。

问题（2026-12-16 实测）
-----------------------
变声服务进程 6 秒墙钟烧了 **53 秒 CPU**（≈8.9 个核常驻），进程 121 个线程，
而 GPU 利用率只有 9%、显存只占 2 GB —— 典型的「CPU 爆表、显卡闲着」。

分阶段计时给出的**墙钟**耗时其实很便宜（整条 pipeline 94 ms/块），
说明 CPU 时间大量花在**等**而不是**算**上。根因是 OpenMP 线程池默认
**主动自旋等待**（OMP_WAIT_POLICY=ACTIVE / libiomp 的 KMP_BLOCKTIME 默认 200ms）：
`torch`（14 线程）、`faiss`（20 线程）、`numpy/scipy` 的池会同时空转抢核。

实测对照（同一段 20 块，真模型真引擎，20 核机器）：

    A 现状（torch=14 / faiss=20）        CPU/墙钟 = 5.81×   CPU 1279 ms/块
    B 限线程（torch=4 / faiss=2）        CPU/墙钟 = 1.48×   CPU  299 ms/块  (−77%)
    C 限线程 + 不自旋                    CPU/墙钟 = 1.49×   CPU  299 ms/块

墙钟还略快了（220 → 202 ms/块），因为不再互相抢核。

本模块做什么
------------
1. **在 import torch 之前**设好环境变量（OMP_WAIT_POLICY / KMP_BLOCKTIME）——
   必须在 OpenMP 运行时初始化前设，事后 os.environ 改是**无效**的
   （实测：模式 C 与模式 B 完全一样，说明当时设晚了）。
2. 限制 torch 的 intra-op 线程数（CPU 侧的张量运算）。
3. 限制 faiss 的 OpenMP 线程数（索引检索）。

⚠️ 只影响 CPU 侧的线程池，**不改变任何数值结果**（faiss 检索结果与线程数无关，
torch 的 CPU 线程数只影响并行度不影响数值）。
"""
from __future__ import annotations

import os

# 必须在 numpy / torch / faiss 被 import 之前设置
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")     # Intel OpenMP（torch on Windows）
os.environ.setdefault("OMP_NUM_THREADS", "4")

TORCH_THREADS = int(os.environ.get("VC_TORCH_THREADS", "4"))
FAISS_THREADS = int(os.environ.get("VC_FAISS_THREADS", "2"))


def apply(force: bool = False) -> dict:
    """应用线程限制。返回实际生效的配置（供日志/状态显示）。"""
    info = {"torch_threads": None, "faiss_threads": None,
            "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY")}
    try:
        import torch
        if force or torch.get_num_threads() > TORCH_THREADS:
            torch.set_num_threads(TORCH_THREADS)
        info["torch_threads"] = torch.get_num_threads()
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = str(e)
    try:
        import faiss
        if force or faiss.omp_get_max_threads() > FAISS_THREADS:
            faiss.omp_set_num_threads(FAISS_THREADS)
        info["faiss_threads"] = faiss.omp_get_max_threads()
    except Exception as e:  # noqa: BLE001
        info["faiss_error"] = str(e)
    return info
