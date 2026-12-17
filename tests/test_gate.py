# -*- coding: utf-8 -*-
"""core/gate.py 的单元测试：噪声门限的判定（迟滞）与输出整形（软边）。

跑法：
    python test_gate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.gate import NoiseGate  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ✅ {name}")
    else:
        print(f"  ❌ {name}  {detail}")
        FAILS.append(name)


def main():
    print("=== 1. 迟滞：块级抖动不再把词切碎 ===")
    g = NoiseGate(-45.0, fade_ms=10.0, hysteresis_db=3.0)
    # 说话时电平在门限附近抖动：-46（低于门限）→ -44（高于门限）→ -46 → -44 …
    seq = [-46.0, -44.0, -46.0, -44.0, -46.0, -44.0]
    dec = [g.decide(d) for d in seq]
    # 第一个 -46 应该判静音（还没进入说话状态），之后进入说话状态就一直保持
    check("第一次低于门限 → 静音", dec[0] is False, f"dec={dec}")
    check("进入说话状态后保持（迟滞）", all(dec[1:]), f"dec={dec}")
    # 迟滞窗口内（低于门限但高于 门限-3dB）不关门
    g2 = NoiseGate(-45.0, hysteresis_db=3.0)
    g2.decide(-44.0)          # 开门
    check("门限 -3dB 以内不关门",
          g2.decide(-46.0) is True, "应保持说话状态")
    check("低于 门限-3dB 才关门",
          g2.decide(-49.0) is False, "应关门")
    # 门限关闭时永远开着
    g3 = NoiseGate(-99.0)
    check("门限关闭 → 永远开着", all(g3.decide(-80.0) for _ in range(5)))

    print("\n=== 2. 软边：进出静音没有硬跳变 ===")
    sr = 44100
    g4 = NoiseGate(-45.0, fade_ms=10.0)
    g4.prepare(sr)
    n = 2205
    # 有声块：满幅正弦
    loud = (np.sin(np.arange(n) * 0.05) * 0.5).astype(np.float32)
    out_loud = g4.shape(loud, True)
    # 静音块：全零
    out_sil = g4.shape(np.zeros(n, np.float32), False)
    d = np.abs(np.diff(out_sil.astype(np.float64)))
    # 静音块内部：除了开头那一小段淡出，其余必须是 0
    fade_n = int(sr * 10 / 1000)
    inner = d[fade_n + 10:]
    check("静音块内部没有跳变", inner.max() < 1e-6, f"max={inner.max():.3g}")
    # 淡出段：波形 = 上一块尾巴 × 递减斜坡
    head = out_sil[:fade_n]
    ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    tail_ref = out_loud[-fade_n:]
    expect = (tail_ref * ramp).astype(np.float32)
    check("淡出段 = 上一块尾巴 × 递减斜坡",
          np.max(np.abs(head - expect)) < 1e-5,
          f"max={np.max(np.abs(head - expect)):.3g}")
    w = 64
    env = [np.sqrt(np.mean(head[i:i + w] ** 2)) for i in range(0, fade_n - w, w // 2)]
    check("淡出段包络单调下降",
          all(env[i + 1] <= env[i] + 1e-6 for i in range(len(env) - 1)),
          f"{env[:4]}…")
    check("淡出起点承接上一块尾巴",
          abs(out_sil[0] - out_loud[-fade_n]) < 1e-6,
          f"{out_sil[0]} vs {out_loud[-fade_n]}")
    # 淡入：静音 → 有声，交界处不跳变
    g5 = NoiseGate(-45.0, fade_ms=10.0)
    g5.prepare(sr)
    g5.shape(np.zeros(n, np.float32), False)
    out_in = g5.shape(loud, True)
    d2 = np.abs(np.diff(out_in.astype(np.float64)))
    boundary = d2[:fade_n + 20].max()
    check("淡入交界处没有硬跳变",
          boundary < 0.5 * np.abs(loud).max(),
          f"boundary={boundary:.4f} vs 幅度 {np.abs(loud).max():.4f}")

    print("\n=== 3. 长度不变（环形缓冲记账不能漂）===")
    check("有声块长度不变", len(out_loud) == n)
    check("静音块长度不变", len(out_sil) == n)
    check("淡入块长度不变", len(out_in) == n)

    print("\n=== 4. 关掉软边时退回旧的硬切零行为 ===")
    g6 = NoiseGate(-45.0)
    g6.prepare(sr)
    z = g6.shape(np.zeros(n, np.float32), False)
    check("硬切零：整块为 0", np.abs(z).max() == 0.0)

    print()
    if FAILS:
        print(f"❌ 失败 {len(FAILS)} 项: {FAILS}")
        sys.exit(1)
    print("✅ 全部通过")


if __name__ == "__main__":
    main()
