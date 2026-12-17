# -*- coding: utf-8 -*-
"""音频基础件：重采样 + 环形缓冲。

从 voice_changer_rt.py 抽出来的公共部分（CLI 工具和 Web 服务共用一份实现）。
"""
import numpy as np


def make_resampler(in_sr, out_sr):
    """多相重采样（resample_poly），带正确的中间态管理。

    坑（曾导致实时链路信号断断续续、电平极低）：
    resample_poly 的输出长度 = ceil(len(buf) * up / down)。
    原实现按 `need = ceil(len*up/down) + 64` 来裁剪并只消耗
    `consumed = len(y)*down/up` 个输入样本 → 每块多算 64 样本却没消耗，
    缓冲越积越偏，最终每块几乎产不出数据（信号断、电平低两个数量级）。

    正确做法：整块输入一次性重采样，输出取满，消耗掉全部输入。
    多相滤波器的群延迟由 resample_poly 自己处理。
    """
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(int(in_sr), int(out_sr))
    up, down = int(out_sr // g), int(in_sr // g)

    def do(x):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if in_sr == out_sr:
            return x
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        y = resample_poly(x, up, down)
        return np.asarray(y, dtype=np.float32)

    return do


class RingBuffer:
    """单生产者单消费者环形缓冲（float32）。

    用于把「引擎按块产出」和「声卡按帧回调消费」解耦：
    引擎写入连续样本，回调顺序读出，不丢样本、不产生空洞。
    """

    def __init__(self, capacity):
        self.cap = capacity
        self.buf = np.zeros(capacity, dtype=np.float32)
        self.wpos = 0
        self.rpos = 0
        self.size = 0
        self.dropped = 0      # 被挤掉的样本数（环形缓冲溢出 → 音频断层）
        self.written = 0      # 累计写入样本数
        self.read_n = 0       # 累计读出样本数
        self.short_reads = 0   # 读的时候不够（欠载 → 补零 → 咔哒）

    def write(self, data):
        data = np.asarray(data, dtype=np.float32).reshape(-1)
        n = len(data)
        if n >= self.cap:
            data = data[-self.cap:]
            n = self.cap
        if self.size + n > self.cap:
            drop = self.size + n - self.cap
            self.dropped += int(drop)
            self.rpos = (self.rpos + drop) % self.cap
            self.size -= drop
        idx = (self.wpos + np.arange(n)) % self.cap
        self.buf[idx] = data
        self.wpos = (self.wpos + n) % self.cap
        self.size += n
        self.written += n

    def read(self, out):
        """读入 out 数组，返回实际读到的样本数。"""
        need = len(out)
        n = min(need, self.size)
        if n <= 0:
            self.short_reads += 1
            return 0
        idx = (self.rpos + np.arange(n)) % self.cap
        out[:n] = self.buf[idx]
        if n < need:
            out[n:] = 0
            self.short_reads += 1
        self.rpos = (self.rpos + n) % self.cap
        self.size -= n
        self.read_n += n
        return n


class StreamingResampler:
    """跨块连续的 resample_poly —— 修「每块单独重采样在块边界留下阶跃」。

    为什么需要它：`resample_poly` 是**无状态**的，每块都从零状态启动 FIR 滤波器，
    于是每个块边界都会留下一个不连续（实测 44100→16000 那级：块边界跳变是
    块内的 **5.15 倍**，绝对幅度约为信号的 3~6% ≈ −25 dB → 听得见的"嗒"，
    每 200 ms 一次 = 每秒 5 声，越响越明显）。

    怎么修：把上一块的**尾巴**（P 个样本）留在手里，下一块到来时
    `尾巴 + 新块` 一起重采样，再**精确对齐**后只取属于新块的那一段。
      · 每块输出长度和普通版**完全一样**（ceil(N*up/down)）→ 下游记账不用改
      · 滤波器记忆被保留 → 块边界不再有阶跃
      · 跨块状态：只有 `self._tail`

    对齐：scipy 的 resample_poly = 上采样 → 与 h 卷积 → 取 [down-1::down]，
    所以输出样本 j 对应的输入位置 ≈ (j*down + down - 1)/up。
    拼接后新块起点在输入位置 P → 输出索引 j0 = (P*up - (down-1)) // down。
    """

    def __init__(self, in_sr, out_sr, keep_ms=None):
        from math import gcd
        self.in_sr = int(in_sr)
        self.out_sr = int(out_sr)
        g = gcd(self.in_sr, self.out_sr)
        self.up = self.out_sr // g
        self.down = self.in_sr // g
        # 要保留的尾巴：至少覆盖滤波器记忆（half_len = 10*max(up,down)）
        half_len = 10 * max(self.up, self.down)
        if keep_ms is None:
            keep = 2 * half_len
        else:
            keep = int(self.in_sr * keep_ms / 1000.0)
        # 取 down 的倍数 → P*up/down 是整数，对齐不会漂
        self.keep = max(self.down, ((keep // self.down) + 1) * self.down)
        self._tail = np.zeros(0, dtype=np.float32)

    def __call__(self, x):
        from scipy.signal import resample_poly
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)
        if self.in_sr == self.out_sr:
            return x.astype(np.float32, copy=True)
        # 2026-12-16 修 BUG：
        #   原实现固定用 j0 = keep*up//down 来对齐「新块在拼接后的 cat 里的起点」，
        #   但**第一块**的 cat 就是 x 本身（新块起点 = 0），keep 是按「有历史」
        #   算的 → 第一块会整块取空（输出全零）。
        #   更糟的是 self._tail 初始长度 = len(x)（可能 < keep），
        #   第二块起新块在 cat 里的起点是 len(tail) 而不是 keep
        #   → j0 算错 → **每块都错位固定的样本数**
        #   → 播放端 40k→44.1k 那级实测错位 1200 样本（27 ms）
        #   → 音频被切成错位的片段 → 听起来「严重很多」。
        # 现在：j0 按实际 tail 长度算，且 tail 永远补足到 keep（左侧补零）。
        if self._tail.size:
            cat = np.concatenate([self._tail, x])
            j0 = int(len(self._tail) * self.up // self.down)
        else:
            cat = x
            j0 = 0
        y = resample_poly(cat.astype(np.float64), self.up, self.down)
        want = int(np.ceil(len(x) * self.up / self.down))
        out = y[j0:j0 + want]
        if len(out) < want:                      # 补齐
            out = np.concatenate([out, np.zeros(want - len(out))])
        if cat.size >= self.keep:
            self._tail = cat[-self.keep:].copy()
        else:
            self._tail = np.concatenate(
                [np.zeros(self.keep - cat.size, dtype=np.float32), cat]).astype(np.float32)
        return out.astype(np.float32, copy=False)
