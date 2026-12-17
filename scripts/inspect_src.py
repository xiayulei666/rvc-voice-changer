#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查原始测试语音的实际内容：波形、分段能量、是否有语音。"""
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

y, sr = sf.read(os.path.join(ROOT, "audio", "test_zh.wav"), dtype="float32")
print(f"shape={y.shape} sr={sr} dur={len(y)/sr:.2f}s")
print(f"peak={np.abs(y).max():.4f} rms={np.sqrt((y**2).mean()):.5f}")

win = int(0.1 * sr)
n = len(y) // win
print("\n每 0.1s 的 RMS（找语音段）:")
row = []
for i in range(n):
    seg = y[i*win:(i+1)*win]
    row.append(float(np.sqrt((seg**2).mean())))
for i in range(0, n, 10):
    chunk = row[i:i+10]
    bar = "".join("#" if v > 0.02 else ("." if v > 0.005 else " ") for v in chunk)
    print(f"  {i*0.1:5.1f}s |{bar}| max={max(chunk):.4f}")

# 找 RMS 最高的连续段
print("\n最响的 1 秒窗口:")
best = max(range(0, n - 10), key=lambda i: sum(row[i:i+10]))
print(f"  起点 {best*0.1:.1f}s, 该段 RMS={np.sqrt((y[best*win:(best+10)*win]**2).mean()):.4f}")

# 静音比例
sil = sum(1 for v in row if v < 0.005)
print(f"\n静音占比: {sil}/{n} = {sil/n*100:.0f}%")
