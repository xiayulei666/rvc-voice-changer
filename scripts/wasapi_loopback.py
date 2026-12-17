#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WASAPI 回环采集（loopback capture）：录下「系统默认播放设备实际播放出去的东西」。

为什么需要它
------------
变声器的延迟有两段：
    ① 变声器自己（采集块 + RVC 推理 + 重采样）——已用 Voicemeeter 录回实测过 222 ms
    ② Windows 播放端点这一段（混音引擎 + 音效 APO + 声卡驱动缓冲）——**之前测不了**

②之所以测不了，是因为普通设备没有「录回自己输出」的能力。
Windows 10 起支持 **WASAPI loopback**：对任意渲染端点开一个采集流，
拿到的就是这个端点真实播放的内容（已过 APO 效果链）。
把它和麦克风采集流对时间轴做互相关，就能得到 **说话 → 听到** 的总延迟。

局限（必须知道）：
    - loopback 抓到的是**声卡硬件之前**的数据 → 不含 USB 传输 + DAC 的物理延迟
      （SPDIF 那部分是几十 ms 量级，不是秒级）
    - 所以本工具量到的是「系统数字链路」的延迟，物理上听到的还要再加硬件那点

实现坑（踩过，勿改回去）
------------------------
comtypes 对**全是 out 参数**的 COM 方法，调用形式是「无参调用 + 结果从返回值拿」：
    cl.GetMixFormat()            → 返回 LP_WAVEFORMATEX
    cl.GetService(byref(iid))    → 返回 (ppv,)
手写接口时如果按「传 byref 指针」的常规写法调，会报
    TypeError: call takes exactly 1 arguments (2 given)

用法：
    python wasapi_loopback.py out.wav 10          # 录默认播放设备 10 秒
"""
import ctypes
import sys
import time
from ctypes import (POINTER, Structure, byref, c_int64, c_uint8, c_uint32,
                    c_void_p, cast)

import numpy as np

import comtypes
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

from pycaw.api.audioclient.depend import WAVEFORMATEX as PycawWAVEFORMATEX

from ctypes.wintypes import DWORD, WORD

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
WAVE_FORMAT_IEEE_FLOAT = 3


class WAVEFORMATEX(Structure):
    """自己定义（比 pycaw 的多一个 cbSize，标准 18 字节布局）。"""
    _fields_ = [("wFormatTag", WORD), ("nChannels", WORD),
                ("nSamplesPerSec", DWORD), ("nAvgBytesPerSec", DWORD),
                ("nBlockAlign", WORD), ("wBitsPerSample", WORD), ("cbSize", WORD)]


class IAudioClient(IUnknown):
    """**按 Windows SDK (audiocli.h) 的真实 vtable 顺序**声明。

    坑：pycaw 自带的 IAudioClient 少声明了 GetCurrentReadIndex / GetDeviceFormat，
    vtable 索引会错位 → GetService 取不到 IAudioCaptureClient（E_NOINTERFACE）。
    这里自己按 SDK 顺序声明，索引自然对。
    """
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = (
        COMMETHOD([], HRESULT, "Initialize",
                  (["in"], c_uint32, "ShareMode"),
                  (["in"], c_uint32, "StreamFlags"),
                  (["in"], c_int64, "hnsBufferDuration"),
                  (["in"], c_int64, "hnsPeriodicity"),
                  (["in"], c_int64, "hnsStartTime"),
                  (["in"], c_void_p, "pFormat"),
                  (["in"], POINTER(GUID), "pSessionGuid")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "pNumBufferFrames")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(c_int64), "phnsLatency")),
        COMMETHOD([], HRESULT, "GetCurrentReadIndex", (["out"], POINTER(c_uint32), "pu32DeviceIndex")),
        COMMETHOD([], HRESULT, "GetDevicePeriod",
                  (["out"], POINTER(c_int64), "phnsDefaultDevicePeriod"),
                  (["out"], POINTER(c_int64), "phnsMinimumDevicePeriod")),
        COMMETHOD([], HRESULT, "GetMixFormat",
                  (["out"], POINTER(POINTER(PycawWAVEFORMATEX)), "ppDeviceFormat")),
        COMMETHOD([], HRESULT, "GetDeviceFormat",
                  (["in"], c_uint32, "StreamIndex"),
                  (["out"], POINTER(POINTER(PycawWAVEFORMATEX)), "ppFormat")),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], c_void_p, "eventHandle")),
        COMMETHOD([], HRESULT, "GetService",
                  (["in"], POINTER(GUID), "iid"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppv")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "SetBufferSize", (["in"], c_uint32, "BufferSize")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "pNumPaddingFrames")),
        COMMETHOD([], HRESULT, "IsFormatSupported",
                  (["in"], c_uint32, "ShareMode"),
                  (["in"], POINTER(PycawWAVEFORMATEX), "pFormat"),
                  (["out"], POINTER(POINTER(PycawWAVEFORMATEX)), "ppClosestMatch")),
    )


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
    _methods_ = (
        COMMETHOD([], HRESULT, "GetBuffer",
                  (["out"], POINTER(POINTER(c_uint8)), "ppData"),
                  (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                  (["out"], POINTER(c_uint32), "pFlags"),
                  (["out"], POINTER(c_int64), "ppDeviceTimestamp"),
                  (["out"], POINTER(c_int64), "ppQPCValue")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
        COMMETHOD([], HRESULT, "GetNextPacketSize",
                  (["out"], POINTER(c_uint32), "pNumFramesInNextPacket")),
    )


class LoopbackCapture:
    def __init__(self, device=None):
        from pycaw.pycaw import AudioUtilities
        self.dev = device if device is not None else AudioUtilities.GetSpeakers()
        raw = self.dev._dev.Activate(IAudioClient._iid_, comtypes.CLSCTX_ALL, None)
        self.client = cast(raw, POINTER(IAudioClient))
        fmt = self.client.GetMixFormat()          # 无参调用 → LP_WAVEFORMATEX
        fmt = fmt.contents if hasattr(fmt, "contents") else fmt
        self.sr = int(fmt.nSamplesPerSec)
        self.ch = int(fmt.nChannels)
        self.mix_tag = int(fmt.wFormatTag)
        self.mix_bits = int(fmt.wBitsPerSample)
        self.capture = None

    def initialize(self):
        # Initialize 是 **7 个参数**（中间还有 hnsStartTime），
        # 少传一个就会把 pFormat 顶掉 → 引擎报 E_POINTER。
        # 这里直接手填 18 字节的 WAVEFORMATEX buffer（pycaw 的结构只有 16 字节，
        # 缺 cbSize，引擎读 18 字节会越界），再 cast 成引擎要的指针类型。
        import struct
        align = 4 * self.ch
        buf = ctypes.create_string_buffer(18)
        struct.pack_into("<HHIIHHH", buf, 0,
                         WAVE_FORMAT_IEEE_FLOAT, self.ch, self.sr,
                         self.sr * align, align, 32, 0)
        pfmt = cast(buf, c_void_p)
        flags = (AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                 AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
        self.client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 0, 0, 0, pfmt, None)

    def get_service(self):
        res = self.client.GetService(byref(IAudioCaptureClient._iid_))
        ppv = res[0] if isinstance(res, tuple) else res
        self.capture = cast(ppv, POINTER(IAudioCaptureClient))

    def start(self):
        self.client.Start()

    def stop(self):
        self.client.Stop()

    def read_packet(self):
        res = self.capture.GetNextPacketSize()
        n = int(res[0]) if isinstance(res, tuple) else int(res)
        if n == 0:
            return None
        data, avail, flags, _ts, _qpc = self.capture.GetBuffer()
        frames = int(avail)
        out = None
        if frames and not (int(flags) & AUDCLNT_BUFFERFLAGS_SILENT):
            arr = np.ctypeslib.as_array(data, shape=(frames * self.ch,)).astype(np.float32)
            out = arr.reshape(-1, self.ch).mean(axis=1).astype(np.float32)
        self.capture.ReleaseBuffer(frames)
        return out

    def capture_seconds(self, seconds):
        self.initialize()
        self.get_service()
        self.start()
        chunks = []
        total = 0
        target = int(self.sr * seconds)
        t0 = time.time()
        while total < target and time.time() - t0 < seconds + 3:
            data = self.read_packet()
            if data is None:
                time.sleep(0.004)
                continue
            chunks.append(data)
            total += len(data)
        self.stop()
        if not chunks:
            return np.zeros(0, dtype=np.float32), self.sr
        return np.concatenate(chunks)[:target], self.sr


def capture_loopback(seconds=10.0, device=None):
    cap = LoopbackCapture(device)
    return cap.capture_seconds(seconds)


def main():
    import argparse
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("seconds", type=float, nargs="?", default=10.0)
    args = ap.parse_args()
    cap = LoopbackCapture()
    print(f"端点: {cap.dev.FriendlyName}  mix格式: {cap.mix_tag}/{cap.mix_bits}bit "
          f"{cap.ch}ch {cap.sr}Hz")
    y, sr = cap.capture_seconds(args.seconds)
    sf.write(args.out, y, sr)
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    print(f"已录 {len(y)/sr:.2f}s @ {sr}Hz -> {args.out}  rms={rms:.6f}")


if __name__ == "__main__":
    main()
