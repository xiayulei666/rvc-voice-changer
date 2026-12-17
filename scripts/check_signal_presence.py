#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查录音里到底有没有那段测试语音（互相关 + 延迟扫描）。

用文件 dbg_in.wav（麦克风输入）/ dbg_out.wav（引擎输出），
与原始 test_zh.wav 做互相关，找出：
  - 最佳滞后（管线延迟）
  - 最佳相关系数（信号是否完好）
  - 波形包络是否与原始一致

用法: python check_signal_presence.py <录音.wav>
"""
import os
import sys

import numpy as np
import soundfile as sf

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio", "test_zh.wav")


def main():
    path = sys.argv[1]
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    ref, rsr = sf.read(SRC, dtype="float32", always_2d=True)
    ref = ref.mean(axis=1)
    print(f"录音 {path}: {len(y)/sr:.2f}s @ {sr}Hz  rms={np.sqrt(np.mean(y**2)):.6f}")
    print(f"原始 {SRC}: {len(ref)/rsr:.2f}s @ {rsr}Hz  rms={np.sqrt(np.mean(ref**2)):.6f}")

    # 统一到 16k 比较（快）
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(16000, sr)
    a = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    b = resample_poly(ref, 16000 // g, rsr // g).astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()

    # 归一化互相关（用 FFT）
    n = 1
    while n < len(a) + len(b):
        n *= 2
    A = np.fft.rfft(a, n)
    B = np.fft.rfft(b, n)
    corr = np.fft.irfft(A * np.conj(B), n)
    corr = np.concatenate((corr[-(len(b) - 1):], corr[:len(a)]))
    lags = np.arange(-(len(b) - 1), len(a))
    lim = 16000 * 3
    mask = np.abs(lags) <= lim
    idx = int(np.argmax(np.where(mask, corr, -np.inf)))
    lag = lags[idx]
    c = corr[idx] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    print(f"\n最佳滞后 = {lag/16*1000:+.0f} ms   相关系数 = {c:.4f}")

    # 对齐后比较包络
    if lag >= 0:
        aa, bb = a[:max(0, len(a) - lag)], b[lag:lag + max(0, len(a) - lag)]
    else:
        aa, bb = a[-lag:], b[:len(a) + lag]
    k = min(len(aa), len(bb))
    aa, bb = aa[:k], bb[:k]
    if k > 16000:
        # 100ms 包络对比
        w = 1600
        ea = np.sqrt(np.mean(aa[:len(aa) // w * w].reshape(-1, w) ** 2, axis=1))
        eb = np.sqrt(np.mean(bb[:len(bb) // w * w].reshape(-1, w) ** 2, axis=1))
        m = min(len(ea), len(eb))
        ec = float(np.dot(ea[:m], eb[:m]) /
                   (np.linalg.norm(ea[:m]) * np.linalg.norm(eb[:m]) + 1e-12))
        print(f"对齐后 100ms 包络相关系数 = {ec:.4f}")
        print(f"录音包络前 20 段: " + " ".join(f"{v:.3f}" for v in ea[:20]))
        print(f"原始包络前 20 段: " + " ".join(f"{v:.3f}" for v in eb[:20]))


if __name__ == "__main__":
    main()
