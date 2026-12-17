#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量「Windows 播放端点自己」的延迟：MME vs WASAPI。

为什么能量
----------
PortAudio 的输出回调带 `time_info.outputBufferDacTime`——这一块数据**在 DAC 上真正发声的时刻**。
回调里同时记一下 `time_info.currentTime`（PortAudio 时钟）和 `time.perf_counter()`，
把两个时钟对齐后就能算出：

    端点延迟 = outputBufferDacTime - 当前时刻

这等于「数据提交给声卡后，还要等多久才真正出声」，也就是
Windows 混音引擎缓冲 + 音效 APO + 驱动缓冲的总和。
变声器自己的延迟不在这里（那是另一段，已用 Voicemeeter 录回实测 = 222 ms）。

用法:
    python measure_out_latency.py            # 量默认播放设备的各 API
"""
import sys
import time

import numpy as np

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
sys.path.insert(0, HERE)


def measure(idx, sr, ch, seconds=1.5, label=""):
    import sounddevice as sd
    lat = []
    rec = []

    def cb(outdata, frames, time_info, status):
        now_perf = time.perf_counter()
        ct = getattr(time_info, "currentTime", None)
        dac = getattr(time_info, "outputBufferDacTime", None)
        rec.append((now_perf, ct, dac))
        if ct is not None and dac is not None:
            # perf_counter 与 PortAudio 时钟的偏移
            offset = ct - now_perf
            lat.append((dac - now_perf - offset) * 1000.0)

    stream = sd.OutputStream(device=idx, channels=ch, samplerate=sr,
                             dtype="float32", blocksize=1024, callback=cb)
    with stream:
        stream.start()
        # 回调流不能 write（PortAudio 报 -9976）。
        # 不写数据时设备照样按自己的时钟拉静音，时间戳与真实播放路径一致。
        time.sleep(seconds)
    if not rec:
        return None
    out = {"label": label, "idx": idx, "sr": sr, "n_cb": len(rec)}
    if lat:
        a = np.array(lat)
        out["latency_ms"] = (float(np.median(a)), float(a.min()), float(a.max()))
    else:
        out["latency_ms"] = None
        out["note"] = "该 API 不提供 DAC 时间戳（outputBufferDacTime=None）"
    # 也算一下「回调 currentTime 与我们写入时刻的关系」，供人工核对
    out["first_cb"] = rec[0]
    out["last_cb"] = rec[-1]
    return out


def main():
    import sounddevice as sd
    devs = sd.query_devices()
    default_out = sd.query_devices(kind="output")
    name = default_out["name"]
    print(f"Windows/PortAudio 默认播放设备: [{default_out['index']}] {name}")
    print(f"PortAudio 默认设备号: {sd.default.device}\n")

    targets = []
    for i, d in enumerate(devs):
        if d["max_output_channels"] < 1:
            continue
        if not (name.lower()[:12] in d["name"].lower() or
                d["name"].lower()[:12] in name.lower()):
            continue
        api = sd.query_hostapis()[d["hostapi"]]["name"]
        targets.append((i, d, api))

    print(f"{'idx':>4} {'api':>14} {'sr':>7} {'ch':>3}   端点延迟(中位/最小/最大 ms)")
    for i, d, api in targets:
        try:
            r = measure(i, int(d["default_samplerate"]), 2, label=d["name"])
        except Exception as e:
            print(f"{i:>4} {api:>14} {d['default_samplerate']:>7.0f}   打不开: {e}")
            continue
        if r is None:
            print(f"{i:>4} {api:>14} {d['default_samplerate']:>7.0f}   无回调")
            continue
        if r["latency_ms"]:
            med, lo, hi = r["latency_ms"]
            print(f"{i:>4} {api:>14} {d['default_samplerate']:>7.0f} {2:>3}   "
                  f"{med:8.1f} / {lo:.1f} / {hi:.1f}")
        else:
            print(f"{i:>4} {api:>14} {d['default_samplerate']:>7.0f} {2:>3}   "
                  f"{r['note']}")


if __name__ == "__main__":
    main()
