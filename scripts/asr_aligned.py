#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""归一化 + 对齐后再做 ASR 验证。

为什么需要：VoiceMeeter 这一段会衰减约 10 倍并引入几百毫秒延迟，
直接送 ASR 会因电平过低 + 时间错位而失败（CER 96%）。
这里做「峰值归一化 + 互相关对齐」，检验**内容本身**是否完好。

用法: python asr_aligned.py <录音.wav> [输出路径] [--force]

坑（曾踩）：第二个位置参数是**输出路径**，不是「参考音频」。
误把它当成参考、传了个已有录音文件名 → 脚本把输入归一化后写到那个文件，
**把原始录音冲掉了**（实测：输出与输入相关性 0.99999，整段是同一份数据）。
现在默认拒绝覆盖已存在的文件，要覆盖加 --force。
"""
import os
import sys

import numpy as np
import soundfile as sf

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio", "test_zh.wav")


def load(p):
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def align_to_ref(rec, sr, ref, rsr, max_shift_s=3.0):
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(16000, sr)
    a = resample_poly(rec, 16000 // g, sr // g).astype(np.float32)
    g2 = gcd(16000, rsr)
    b = resample_poly(ref, 16000 // g2, rsr // g2).astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()
    n = 1
    while n < len(a) + len(b):
        n *= 2
    A = np.fft.rfft(a, n)
    B = np.fft.rfft(b, n)
    corr = np.fft.irfft(A * np.conj(B), n)
    corr = np.concatenate((corr[-(len(b) - 1):], corr[:len(a)]))
    lags = np.arange(-(len(b) - 1), len(a))
    mask = np.abs(lags) <= 16000 * max_shift_s
    idx = int(np.argmax(np.where(mask, corr, -np.inf)))
    lag = lags[idx]
    c = corr[idx] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return lag / 16 * 1000, c


def main():
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    rec, sr = load(path)
    ref, rsr = load(REF)
    print(f"录音 {path}: {len(rec)/sr:.2f}s rms={np.sqrt(np.mean(rec**2)):.6f}")

    shift_ms, c = align_to_ref(rec, sr, ref, rsr)
    print(f"与原声最佳对齐: 滞后 {shift_ms:+.0f} ms, 相关系数 {c:.4f}")

    # 峰值归一化到 -3 dBFS
    peak = float(np.abs(rec).max())
    if peak > 0:
        rec = rec * (0.707 / peak)
        print(f"归一化: 峰值 {peak:.4f} -> 0.707")

    dst = out or path.replace(".wav", "_norm.wav")
    if os.path.exists(dst) and "--force" not in sys.argv:
        print(f"[保护] {dst} 已存在，不覆盖（加 --force 才覆盖）。"
              "原始录音被冲掉过一次，别再踩。")
        sys.exit(1)
    sf.write(dst, rec, sr)
    print(f"已存 {dst}")
    print("请对该文件跑 verify_asr.py")


if __name__ == "__main__":
    main()
