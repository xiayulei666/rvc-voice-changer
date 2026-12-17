#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实时模式失败 vs 文件模式成功 —— 定位差异。

同一次运行里同时录：
  dbg_in   —— 变声器收到的麦克风输入（含 Point 6 延迟）
  dbg_out  —— 引擎输出
然后看两者的时间对应关系：引擎输出是否与输入对齐。

判据：
  若 dbg_out 的包络与 dbg_in 的包络（错开引擎延迟后）能对上 → 引擎正常，问题在别处
  若对不上 → 引擎在实时模式下处理错了

用法: python live_align_check.py
"""
import os
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "..", "audio")
SR = 44100


def env_of(y, sr):
    w = int(sr * 0.1)
    n = len(y) // w
    return np.sqrt(np.mean(y[:n * w].reshape(n, w) ** 2, axis=1))


def main():
    y, sr = sf.read(os.path.join(REC, "test_zh.wav"), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(SR, sr)
    y2 = resample_poly(y, SR // g, sr // g).astype(np.float32)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    child = subprocess.Popen(
        [sys.executable, "-u", os.path.join(HERE, "voice_changer_rt.py"),
         "--engine", "rvc",
         "--input", "Voicemeeter Out 6 (Voicemeeter Point 6)", "--input-api", "3",
         "--output", "Voicemeeter Input", "--api", "0", "--block-ms", "200",
         "--record-in", os.path.join(REC, "al_in.wav"),
         "--record", os.path.join(REC, "al_out.wav"),
         "--duration", "50"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env)
    logs = []
    threading.Thread(target=lambda: [logs.append(l.rstrip()) for l in child.stdout],
                     daemon=True).start()

    time.sleep(20)
    data = np.stack([y2] * 8, axis=1)
    w = [0]

    def cb(o, f, t, st):
        n = min(f, len(data) - w[0])
        if n > 0:
            o[:n, 0] = data[w[0]:w[0] + n, 0]
            o[:n, 1] = data[w[0]:w[0] + n, 0]
            w[0] += n
        if w[0] < len(data):
            o[n:] = 0

    with sd.OutputStream(device=97, channels=8, samplerate=SR, dtype="float32",
                         callback=cb, blocksize=1024) as os_:
        os_.start()
        time.sleep(len(y2) / SR + 4)
    time.sleep(4)
    try:
        child.wait(timeout=60)
    except subprocess.TimeoutExpired:
        child.kill()
    time.sleep(1)

    print("\n".join(logs[-8:]))
    print()

    for f in ("al_in.wav", "al_out.wav"):
        p = os.path.join(REC, f)
        if not os.path.exists(p):
            print(f"{f}: 未生成")
            continue
        b, bs = sf.read(p, dtype="float32")
        if b.ndim > 1:
            b = b.mean(axis=1)
        e = env_of(b, bs)
        print(f"{f}: {len(b)/bs:.2f}s rms={np.sqrt(np.mean(b**2)):.6f}")
        print("  包络(0.1s): " + " ".join(f"{v:.3f}" for v in e[:70]))
        globals()[f.replace(".wav", "")] = (e, bs)

    if "al_in" in globals() and "al_out" in globals():
        ei, _ = globals()["al_in"]
        eo, _ = globals()["al_out"]
        m = min(len(ei), len(eo))
        c = float(np.dot(ei[:m], eo[:m]) /
                  (np.linalg.norm(ei[:m]) * np.linalg.norm(eo[:m]) + 1e-12))
        print(f"\n输入 vs 输出 包络相关系数(不补偿延迟) = {c:.4f}")
        best, bl = -9, 0
        for shift in range(-60, 61):
            if shift >= 0:
                a, b = ei[shift:m], eo[:m - shift]
            else:
                a, b = ei[:m + shift], eo[-shift:m]
            if len(a) < 50:
                continue
            cc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            if cc > best:
                best, bl = cc, shift
        print(f"最佳包络对齐: 偏移 {bl*100:+.0f} ms, 相关系数 {best:.4f}")


if __name__ == "__main__":
    main()
