#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把多个候选音色各跑一遍，客观指标对比（F0 中位数 / 谱质心 / 电平）。

干什么用：挑音色时先看数字收敛（是不是真的女声音高、音色变没变），
再用耳朵定稿。**指标只用来缩小范围，最终以耳朵为准。**

用法:
    python compare_voices.py            # 跑全部候选
    python compare_voices.py YunXi 12   # 只跑一个，+12 半音
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "audio", "test_zh.wav")
PY = sys.executable
CANDS = os.path.join(ROOT, "models", "rvc", "candidates")


def f0_median(path):
    import librosa
    y, sr = librosa.load(path, sr=16000, mono=True)
    f0 = librosa.yin(y, fmin=60, fmax=900, sr=16000)
    f0 = f0[np.isfinite(f0)]
    f0 = f0[f0 > 40]
    if f0.size == 0:
        return 0.0, 0.0
    return float(np.median(f0)), float(np.percentile(f0, 90))


def centroid(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n = min(len(y), int(sr * 5))
    z = y[:n] * np.hanning(n)
    S = np.abs(np.fft.rfft(z)) + 1e-12
    f = np.fft.rfftfreq(n, 1 / sr)
    return float((f * S).sum() / S.sum())


def rms(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return float(np.sqrt(np.mean(y ** 2)))


def run(model_pth, index_path, out, pitch, block_ms=200, ctx=0.3):
    cmd = [PY, os.path.join(HERE, "rvc_rt.py"), model_pth, index_path, SRC, out,
           str(block_ms), str(ctx), str(pitch)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("all",):
        name = sys.argv[1]
        pitch = int(sys.argv[2]) if len(sys.argv) > 2 else 12
        todo = [(name, pitch)]
    else:
        todo = [("dafeiyu", 0), ("dafeiyu", 12),
                ("YunXi", 12), ("YalinYujie", 12),
                ("TalkTalkAI", 12), ("Xuejie", 12)]

    print(f"原声 F0 中位/90分位 = {f0_median(SRC)[0]:.0f}/{f0_median(SRC)[1]:.0f} Hz   "
          f"谱质心 {centroid(SRC):.0f} Hz")
    print(f"{'模型':<14}{'变调':>6}{'F0中位':>8}{'F0p90':>8}{'谱质心':>9}{'rms':>9}{'稳态ms':>8}  输出")
    for name, pitch in todo:
        if name == "dafeiyu":
            p = os.path.join(ROOT, "models", "rvc", "dafeiyu.pth")
            i = os.path.join(ROOT, "models", "rvc", "dafeiyu.index")
        else:
            p = os.path.join(CANDS, name, name + ".pth")
            i = os.path.join(CANDS, name, name + ".index")
        if not os.path.exists(p):
            print(f"{name:<14} 缺失，跳过")
            continue
        out = os.path.join(ROOT, "audio", f"cmp_{name}_{pitch:+d}.wav")
        log = run(p, i, out, pitch)
        steady = 0.0
        for line in log.splitlines():
            if "稳态平均/块" in line:
                steady = float(line.split("=")[1].split("ms")[0].strip())
        try:
            f0, f0p = f0_median(out)
            print(f"{name:<14}{pitch:>+6}{f0:>8.0f}{f0p:>8.0f}{centroid(out):>9.0f}"
                  f"{rms(out):>9.4f}{steady:>8.1f}  {os.path.basename(out)}")
        except Exception as e:
            print(f"{name:<14} 失败: {e}")
            print(log[-500:])


if __name__ == "__main__":
    main()
