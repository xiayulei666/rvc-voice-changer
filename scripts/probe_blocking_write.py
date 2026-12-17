#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 MME 输出设备的阻塞写（blocking write）是否可用。

为什么试阻塞写：回调模式下，sounddevice 每 1024 帧回调一次（约 23ms），
而引擎每 200ms 才产出一块 → 必然产生空洞（实测 16~73% 空洞，
ASR 完全失败）。阻塞写由**设备时钟定速**，只要持续 write 就不会有空洞。

用法: python probe_blocking_write.py
"""
import time

import numpy as np
import sounddevice as sd


def main():
    devs = sd.query_devices()
    # MME 条目 = api 0
    outs = [(i, d) for i, d in enumerate(devs)
            if "Voicemeeter Input" in d["name"]
            and d["max_output_channels"] > 0 and d["hostapi"] == 0]
    ins = [(i, d) for i, d in enumerate(devs)
           if "Voicemeeter Out B1" in d["name"]
           and d["max_input_channels"] > 0 and d["hostapi"] == 0]
    print(f"输出候选 {outs}")
    print(f"录音候选 {ins}\n")
    if not outs or not ins:
        return 2

    oi, od = outs[0]
    ii, idd = ins[0]
    och = int(od["max_output_channels"])
    ich = int(idd["max_input_channels"])
    SR = int(od["default_samplerate"])

    cap = int(SR * 12)
    buf = np.zeros((cap, ich), dtype=np.float32)
    pos = [0]

    def cb(indata, frames, t, st):
        n = min(frames, cap - pos[0])
        if n > 0:
            buf[pos[0]:pos[0] + n] = indata[:n]
            pos[0] += n

    rec = sd.InputStream(device=ii, channels=ich, samplerate=SR,
                         dtype="float32", callback=cb, blocksize=1024)
    rec.start()
    time.sleep(0.5)

    # 阻塞写：连续 write 一段已知信号，验证设备时钟定速
    n_total = int(SR * 3)
    t = np.arange(n_total) / SR
    sig = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    data = np.stack([sig] * och, axis=1) if och >= 2 else sig[:, None]

    print(f"阻塞写 {n_total/SR:.1f}s 到 [{oi}] {od['name']}")
    t0 = time.time()
    try:
        with sd.OutputStream(device=oi, channels=och, samplerate=SR,
                             dtype="float32", blocksize=1024) as os_:
            os_.write(data)
            os_.write(np.zeros((int(SR * 1), och), dtype=np.float32))
        dt = time.time() - t0
        print(f"  阻塞写耗时 {dt:.2f}s（应 ≈ 4.0s，由设备时钟定速）")
    except Exception as e:
        print(f"  阻塞写失败: {e}")
        rec.stop()
        return 1

    time.sleep(0.5)
    rec.stop()

    b = buf[:pos[0]]
    m = b.mean(axis=1)
    rms = float(np.sqrt(np.mean(m ** 2)))
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    fr = np.fft.rfftfreq(len(m), 1.0 / SR)
    peak = float(fr[int(np.argmax(spec))])
    print(f"  录回 {len(m)/SR:.2f}s  rms={rms:.6f}  峰值频率={peak:.1f}Hz")
    print(f"  → {'✔ 阻塞写可用，信号完好' if abs(peak-1000)<50 and rms>0.01 else '✘ 异常'}")


if __name__ == "__main__":
    main()
