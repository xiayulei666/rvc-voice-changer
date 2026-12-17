#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Point 设备完整配对扫描：每个 Output (Point N) × 该 Point 的所有采集端。

为什么重做：之前 probe_point_pairs.py 按 "Point 编号" 归组时，同一编号的多个
采集端（'Input (Voicemeeter Point N)' 和 'Voicemeeter Out N (Voicemeeter Point N)'）
只保留了后出现的那个，漏测了一条路。而实测正是这条漏掉的：
    97 Output (Point 6) → 100 Voicemeeter Out 6   通
    97 Output (Point 6) →  98 Input (Point 6)     不通（变声器录它没数据）

用法: python probe_point_full.py
"""
import re
import time

import numpy as np
import sounddevice as sd

TONE_HZ = 1000.0
SR = 44100
PLAY = 0.8


def main():
    devs = sd.query_devices()
    outs = {}
    ins = {}
    for i, d in enumerate(devs):
        m = re.search(r"Voicemeeter Point (\d+)", d["name"])
        if not m or int(d["default_samplerate"]) != SR or d["hostapi"] != 3:
            continue
        num = int(m.group(1))
        if d["max_output_channels"] > 0:
            outs.setdefault(num, []).append((i, d))
        if d["max_input_channels"] > 0:
            ins.setdefault(num, []).append((i, d))

    print(f"Point 编号: {sorted(outs)}\n")
    routes = []
    for num in sorted(outs):
        for oi, od in outs[num]:
            for ii, idd in ins.get(num, []):
                och = int(od["max_output_channels"])
                ich = int(idd["max_input_channels"])
                cap = int(SR * 3)
                buf = np.zeros((cap, ich), dtype=np.float32)
                pos = [0]

                def rcb(indata, frames, t, st):
                    p = pos[0]
                    n = min(frames, cap - p)
                    if n > 0:
                        buf[p:p + n] = indata[:n]
                        pos[0] = p + n

                n_tone = int(SR * PLAY)
                tt = np.arange(n_tone) / SR
                tone = (0.2 * np.sin(2 * np.pi * TONE_HZ * tt)).astype(np.float32)
                tone2 = np.stack([tone] * och, axis=1) if och >= 2 else tone[:, None]
                wpos = [0]

                def ocb(outdata, frames, t, st):
                    n = min(frames, len(tone2) - wpos[0])
                    if n > 0:
                        outdata[:n] = tone2[wpos[0]:wpos[0] + n]
                        wpos[0] += n
                    if wpos[0] < len(tone2):
                        outdata[n:] = 0

                try:
                    rec = sd.InputStream(device=ii, channels=ich, samplerate=SR,
                                         dtype="float32", callback=rcb, blocksize=1024)
                    rec.start()
                    with sd.OutputStream(device=oi, channels=och, samplerate=SR,
                                         dtype="float32", callback=ocb, blocksize=1024) as os_:
                        os_.start()
                        time.sleep(PLAY + 0.25)
                    rec.stop()
                except Exception as e:
                    print(f"  [跳过] Point{num} [{oi}]→[{ii}]: {e}")
                    continue

                b = buf[:pos[0]]
                if len(b) < 1024:
                    continue
                m = b.mean(axis=1)
                rms = float(np.sqrt(np.mean(m ** 2)))
                spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
                freqs = np.fft.rfftfreq(len(m), 1.0 / SR)
                peak = float(freqs[int(np.argmax(spec))])
                ok = rms > 0.003 and abs(peak - TONE_HZ) < 250
                tag = "✔" if ok else " "
                print(f"  {tag} Point{num}: 播[{oi}] {od['name'][:28]:28s} → "
                      f"录[{ii}] {idd['name'][:32]:32s} rms={rms:.5f} @{peak:.0f}Hz",
                      flush=True)
                if ok:
                    routes.append((num, oi, ii))

    print("\n=== 通的所有配对 ===")
    for num, oi, ii in routes:
        print(f"  ✔ Point {num}: 播 [{oi}] → 录 [{ii}]")


if __name__ == "__main__":
    main()
