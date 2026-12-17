# -*- coding: utf-8 -*-
"""噪声门限的**实现**（不是档位）。

背景（2026-12-16）
------------------
默认档位按实际输入电平调（例：`-45` dBFS 时输入电平约 `-45`）→ 约 26% 的块被判静音。
档位不动，但要改的是**判为静音之后怎么处理**：

现状（core/realtime.py 旧写法）：
    低于门限 → out = 全零，直接写进环形缓冲
问题：
    · 「有声块 ↔ 静音块」的交界是**硬跳变**（幅度直接掉到 0）→ 每 200 ms 一次
      → 耳朵里就是固定节奏的「哒哒哒」。
      实测（scripts\\_oneshot_20261215\\diag_gate_tick.py，12 秒带停顿的测试信号，
      真引擎渲染）：硬切零 = 0.2 次/秒，关闭门限 = 0.0 次/秒。
    · 门限正好卡在说话的电平上时，**块级判定会抖动**（说话本身忽大忽小）
      → 一会儿判有声、一会儿判静音 → 词被切碎。

本模块提供两样东西（都不改变「低于门限就不送模型」这个语义）：
    1. **软边**：进出静音各做一次淡入/淡出（默认 10 ms），把硬跳变变成渐变。
    2. **迟滞（hysteresis）**：一旦判定为「有人在说话」，要低到门限**再低 3 dB**
       才重新判静音 → 消除块级抖动，词不再被切碎。
       （迟滞只影响「什么时候重新关门」，不影响「什么时候开门」的档位。）

另外记一条**未验证的假设**（留待将来重做）：
    门限挡掉的块**不调用 engine.process()** → 引擎内部的左上下文（hist）和
    _prev_render 都不推进 → 下一块喂给模型的「前文」缺了中间那 200 ms。
    实测（diag_gate_engine.py）当前指标上看不出差别（A/B 咔哒次数都是 0），
    但这在**模型输入的时间轴**上确实是不连续的，值得以后单独验。
"""
from __future__ import annotations

import numpy as np


class NoiseGate:
    """门限的判定 + 输出整形。档位（dbfs）由用户定，这里只管怎么用。"""

    def __init__(self, dbfs: float = -99.0, fade_ms: float = 10.0,
                 hysteresis_db: float = 3.0):
        self.dbfs = float(dbfs)
        self.fade_ms = float(fade_ms)
        self.hysteresis_db = float(hysteresis_db)
        self.opened = False          # 当前是否「判定为有人在说话」
        self._tail = None            # 上一块输出的尾巴（用于淡出）
        self._fade_n = 0             # 淡入淡出的样本数（播放率域）
        self._sr = 44100

    # ---- 判定 ----
    @property
    def enabled(self) -> bool:
        return self.dbfs > -98.0

    def decide(self, db: float) -> bool:
        """这一块算不算「有人说话」？（带迟滞）"""
        if not self.enabled:
            self.opened = True
            return True
        if self.opened:
            # 已经在说话状态 → 要低到门限再低 hysteresis_db 才关门
            self.opened = db >= (self.dbfs - self.hysteresis_db)
        else:
            self.opened = db >= self.dbfs
        return self.opened

    # ---- 输出整形 ----
    def prepare(self, sr: int):
        """告诉它播放率（用于算淡入淡出的样本数）。"""
        self._sr = int(sr)
        self._fade_n = max(1, int(sr * self.fade_ms / 1000.0))
        self._tail = np.zeros(self._fade_n, dtype=np.float32)
        self.opened = False

    def shape(self, out: np.ndarray, opened: bool) -> np.ndarray:
        """把「有声输出」或「静音」整成没有硬跳变的版本。

        out   : 引擎输出（播放率域，长度 = 一块）
        opened: 这一块是否「有人说话」
        返回 : 同长度的整形后音频
        """
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        n = len(out)
        if self._fade_n <= 0 or n == 0:
            return out
        f = self._fade_n
        if not opened:
            # 淡出：从上一块的尾巴渐隐到 0
            tail = self._tail
            m = min(len(tail), n)
            fade = np.linspace(1.0, 0.0, m, dtype=np.float32)
            head = (tail[:m] * fade).astype(np.float32)
            shaped = np.concatenate([head, np.zeros(n - m, dtype=np.float32)])
        else:
            shaped = out.copy()
            if self._prev_closed:
                # 淡入：从 0 渐显到本块内容
                m = min(f, n)
                ramp = np.linspace(0.0, 1.0, m, dtype=np.float32)
                shaped[:m] = (shaped[:m] * ramp).astype(np.float32)
        self._tail = shaped[-f:].copy() if n >= f else np.pad(
            shaped, (0, f - n)).astype(np.float32)
        self._prev_closed = not opened
        return shaped

    _prev_closed = True
