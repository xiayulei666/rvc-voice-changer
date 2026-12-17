#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比原声 / RVC / LLVC 三个音频的客观指标（产物级，不是中间量）。

指标:
- 时长、峰值、RMS、是否静音
- 基频范围 (F0, 用 librosa.yin) —— 判断音高是否被改变
- 谱质心 (spectral centroid) —— 判断音色是否变化
- 与原声的相关系数 —— 判断内容是否保留
"""
import sys

import librosa
import numpy as np
import soundfile as sf


def analyze(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    dur = len(y) / sr
    peak = float(np.abs(y).max())
    rms = float(np.sqrt((y ** 2).mean()))
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=sr)
    f0v = f0[~np.isnan(f0)]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0].mean()
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=512)[0].mean()
    return {
        "path": path, "sr": sr, "dur": dur, "peak": peak, "rms": rms,
        "f0_med": float(np.median(f0v)) if len(f0v) else float("nan"),
        "f0_n": len(f0v),
        "centroid": float(cent), "zcr": float(zcr), "y": y,
    }


def main():
    files = sys.argv[1:]
    res = [analyze(f) for f in files]
    ref = res[0]["y"]

    hdr = f"{'file':<22}{'dur':>7}{'peak':>8}{'rms':>8}{'F0中位':>9}{'F0帧':>7}{'质心':>9}{'ZCR':>8}{'与原声相关':>11}"
    print(hdr)
    print("-" * len(hdr))
    for r in res:
        n = min(len(ref), len(r["y"]))
        corr = float(np.corrcoef(ref[:n], r["y"][:n])[0, 1]) if n > 100 else float("nan")
        print(f"{r['path'].split(chr(92))[-1]:<22}{r['dur']:>7.2f}{r['peak']:>8.3f}"
              f"{r['rms']:>8.4f}{r['f0_med']:>9.1f}{r['f0_n']:>7d}"
              f"{r['centroid']:>9.0f}{r['zcr']:>8.4f}{corr:>11.3f}")


if __name__ == "__main__":
    main()
