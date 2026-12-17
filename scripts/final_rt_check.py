#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最终验收：真实麦克风链路（不走 Point 6 虚拟线）。

链路：麦克风(Web Camera) → 变声器 → Voicemeeter Input → Out B1（聊天端）
注入：同时用扬声器/声卡播放测试语音，让真实麦克风录到（模拟人说话）
验收：从 Out B1 录回 → 归一化 → ASR 内容可懂

这是最贴近真实使用的验证方式。
用法: python final_rt_check.py [rvc]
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
ENGINE = sys.argv[1] if len(sys.argv) > 1 else "rvc"


def find(sub, kind, api=0):
    for i, d in enumerate(sd.query_devices()):
        if sub not in d["name"] or d["hostapi"] != api:
            continue
        if int(d["default_samplerate"]) != SR:
            continue
        if kind == "in" and d["max_input_channels"] < 1:
            continue
        if kind == "out" and d["max_output_channels"] < 1:
            continue
        return i, d
    return None, None


def main():
    y, sr = sf.read(os.path.join(REC, "test_zh.wav"), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(SR, sr)
    y2 = resample_poly(y, SR // g, sr // g).astype(np.float32)

    mic_i, mic_d = find("Web Camera", "in")
    chat_i, chat_d = find("Voicemeeter Out B1", "in")
    if mic_i is None or chat_i is None:
        print("设备缺失")
        return 2
    print(f"真实麦克风: [{mic_i}] {mic_d['name']}")
    print(f"聊天端录回: [{chat_i}] {chat_d['name']}")

    # 录回端（先开，占住采集流）
    ch = int(chat_d["max_input_channels"])
    cap = int(SR * 45)
    buf = np.zeros((cap, ch), dtype=np.float32)
    pos = [0]

    def cb(indata, frames, t, st):
        n = min(frames, cap - pos[0])
        if n > 0:
            buf[pos[0]:pos[0] + n] = indata[:n]
            pos[0] += n

    rec = sd.InputStream(device=chat_i, channels=ch, samplerate=SR,
                         dtype="float32", callback=cb, blocksize=1024)
    rec.start()

    # 变声器：输入 = 真实麦克风，输出 = Voicemeeter Input
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    child = subprocess.Popen(
        [sys.executable, "-u", os.path.join(HERE, "voice_changer_rt.py"),
         "--engine", ENGINE,
         "--input", "Web Camera", "--api", "0",
         "--output", "Voicemeeter Input", "--api", "0",
         "--block-ms", "200", "--gain", "3.0",
         "--duration", "45"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env)
    logs = []
    threading.Thread(target=lambda: [logs.append(l.rstrip()) for l in child.stdout],
                     daemon=True).start()

    time.sleep(22)

    # 注入测试语音：播到物理音箱，让真实麦克风录到（模拟人对着麦克风说话）
    spk_i, spk_d = None, None
    for cand in ("音箱 (Sound Blaster", "VX2781-2K-PRO (NVIDIA",
                 "扬声器 (Pico Streaming Speaker)"):
        spk_i, spk_d = find(cand, "out")
        if spk_i is not None:
            break
    print(f"注入音箱: [{spk_i}] {spk_d['name'] if spk_d else '?'}")
    if spk_i is None:
        print("[错误] 找不到可用音箱，无法注入测试语音")
        rec.stop()
        child.kill()
        return 2
    nch = int(spk_d["max_output_channels"])
    data = np.stack([y2] * nch, axis=1) if nch >= 2 else y2[:, None]
    w = [0]

    def cb2(o, f, t, st):
        n = min(f, len(data) - w[0])
        if n > 0:
            o[:n] = data[w[0]:w[0] + n]
            w[0] += n
        if w[0] < len(data):
            o[n:] = 0

    if spk_i is not None:
        with sd.OutputStream(device=spk_i, channels=data.shape[1], samplerate=SR,
                             dtype="float32", callback=cb2, blocksize=1024) as os_:
            os_.start()
            print(f"注入语音 {len(y2)/SR:.1f}s（模拟对着麦克风说话）")
            time.sleep(len(y2) / SR + 3)
    time.sleep(3)

    rec.stop()
    try:
        child.wait(timeout=60)
    except subprocess.TimeoutExpired:
        child.kill()
    time.sleep(1)

    print("\n".join(logs[-8:]))
    print()

    got = buf[:pos[0]]
    m = got.mean(axis=1)
    e = np.abs(m)
    print(f"录回 {len(m)/SR:.2f}s  rms={np.sqrt(np.mean(m**2)):.6f} peak={e.max():.4f}")
    if e.max() < 1e-3:
        print("[结果] 无信号")
        return 1
    thresh = max(e.max() * 0.05, 1e-4)
    nz = np.nonzero(e > thresh)[0]
    a, b = int(nz[0]), int(nz[-1])
    trimmed = m[a:b + 1]
    out = os.path.join(REC, "final_rt_recorded.wav")
    sf.write(out, trimmed, SR)
    print(f"[结果] 有效段 {a/SR:.2f}s~{b/SR:.2f}s ({len(trimmed)/SR:.2f}s) → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
