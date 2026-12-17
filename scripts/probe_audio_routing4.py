#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""声卡接线实测 v4：严格限定 VoiceMeeter 实际工作的采样率。

为什么重做：v3 用的是 48kHz 那组设备条目，而本机 Voicemeeter 实际跑在
44.1kHz。同一驱动的 44.1k / 48k 条目是**两套独立的 WDM 流**，
播到 48k 那组不一定能在 44.1k 那组录到 → v3 的结论可能不成立。

方法：44.1k 组内，把 1kHz 试音播到每个输出设备，同时从每个录音设备录回。
输出全部非零通路的组合。

用法: python probe_audio_routing4.py
"""
import time

import numpy as np
import sounddevice as sd

TONE_HZ = 1000.0
PLAY_SECS = 0.6
SETTLE = 0.2
SR = 44100


def main():
    devs = sd.query_devices()
    outs, ins = [], []
    for i, d in enumerate(devs):
        if "Voicemeeter" not in d["name"]:
            continue
        if int(d["default_samplerate"]) != SR:
            continue
        if d["max_output_channels"] > 0:
            outs.append((i, d["name"], int(d["max_output_channels"])))
        if d["max_input_channels"] > 0:
            ins.append((i, d["name"], int(d["max_input_channels"])))
    print(f"@{SR}Hz  输出 {len(outs)} 个 / 录音 {len(ins)} 个")
    for i, n, c in outs:
        print(f"   OUT [{i}] ch={c} {n}")
    for i, n, c in ins:
        print(f"   IN  [{i}] ch={c} {n}")
    print()

    class Rec:
        def __init__(self, ch):
            self.ch = ch
            self.cap = int(SR * 2)
            self.buf = np.zeros((self.cap, ch), dtype=np.float32)
            self.pos = 0

        def cb(self, indata, frames, t, st):
            n = min(frames, self.cap - self.pos)
            if n > 0:
                self.buf[self.pos:self.pos + n] = indata[:n]
                self.pos += n

        def score(self):
            b = self.buf[:self.pos]
            if len(b) < 1024:
                return 0.0, 0.0, 0.0
            m = b.mean(axis=1)
            rms = float(np.sqrt(np.mean(m ** 2)))
            spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
            freqs = np.fft.rfftfreq(len(m), 1.0 / SR)
            band = (freqs > TONE_HZ - 120) & (freqs < TONE_HZ + 120)
            be = float(np.sqrt(np.mean(spec[band] ** 2))) if band.any() else 0.0
            return rms, float(freqs[int(np.argmax(spec))]), be

    recs = []
    streams = []
    for i, nm, ch in ins:
        r = Rec(ch)
        recs.append((i, nm, r))
        try:
            s = sd.InputStream(device=i, channels=ch, samplerate=SR,
                               dtype="float32", callback=r.cb, blocksize=1024)
            s.start()
            streams.append(s)
        except Exception as e:
            print(f"  [跳过] {nm[:30]} ch={ch}: {e}")
            recs.pop()

    routes = []
    for oi, onm, och in outs:
        for _, _, r in recs:
            r.pos = 0
        n = int(SR * PLAY_SECS)
        t = np.arange(n) / SR
        tone = (0.2 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)
        data = np.stack([tone] * och, axis=1) if och >= 2 else tone[:, None]
        try:
            with sd.OutputStream(device=oi, channels=och, samplerate=SR,
                                 dtype="float32", blocksize=1024) as os_:
                os_.start()
                os_.write(data)
        except Exception as e:
            print(f"  [跳过输出] {onm[:30]}: {e}")
            continue
        time.sleep(SETTLE)
        for i, inm, r in recs:
            rms, peak, be = r.score()
            if rms > 0.003 and abs(peak - TONE_HZ) < 250:
                routes.append((onm, inm, rms, peak))
                print(f"  ✔ 播[{onm[:26]:26s}] → 录[{inm[:30]:30s}] rms={rms:.4f} "
                      f"@{peak:.0f}Hz", flush=True)

    for s in streams:
        try:
            s.stop()
        except Exception:
            pass

    print("\n=== 全部通路 ===")
    for onm, inm, rms, peak in routes:
        print(f"  播 [{onm}]  →  录 [{inm}]   rms={rms:.4f} 峰值={peak:.0f}Hz")


if __name__ == "__main__":
    main()
