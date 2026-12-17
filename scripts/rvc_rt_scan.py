#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RVC 实时链路：扫 (块大小, 上下文) 组合，找延迟/音质折中点。

用法: python rvc_rt_scan.py <模型pth> <index>
"""
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rvc_rt import RVCRealtime  # noqa: E402

MODEL, INDEX = sys.argv[1], sys.argv[2]
_TESTWAV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio", "test_zh.wav")
y, sr = sf.read(_TESTWAV, dtype="float32", always_2d=True)
y = y.mean(axis=1)
if sr != 16000:
    import librosa
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)

results = []
for ctx_sec in (0.1, 0.3):
    for block_ms in (100, 200, 500):
        rtc = RVCRealtime(MODEL, INDEX, ctx_sec=ctx_sec, verbose=False)
        bs = int(16000 * block_ms / 1000)
        outs = []
        t0 = time.time()
        for i in range(0, len(y) - bs + 1, bs):
            outs.append(rtc.process(y[i:i + bs]))
        wall = time.time() - t0
        out = np.concatenate(outs)
        st = rtc.stats()
        avg = st["avg_ms"]
        rtf = (block_ms / 1000) / (avg / 1000)
        e2e = avg + block_ms
        results.append((ctx_sec, block_ms, avg, rtf, e2e, wall, len(out)))
        print(f"ctx={ctx_sec}s block={block_ms:3d}ms  稳态 {avg:7.2f} ms/块  "
              f"RTF={rtf:.3f}  e2e={e2e:6.1f} ms  墙钟 {wall:5.2f}s", flush=True)
        del rtc
        import torch
        torch.cuda.empty_cache()

print("\n=== 汇总（按端到端延迟排序）===")
for r in sorted(results, key=lambda x: x[4]):
    flag = "实时可行" if r[3] > 1 else "慢于实时"
    print(f"  ctx={r[0]}s block={r[1]:3d}ms  {r[2]:7.2f} ms/块  RTF={r[3]:.3f}  "
          f"e2e={r[4]:6.1f} ms  {flag}")
