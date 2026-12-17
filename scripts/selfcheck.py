#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
selfcheck — 环境 / 依赖 / 模型 / RVC 实时引擎 自检

跑正式流程前先跑这个，避免"跑到一半才炸"。检查项：
  1. 依赖可导入（torch / faiss / sounddevice / fastapi / transformers ...）
  2. CUDA 可用（RVC 实时推理必须走 NVIDIA GPU）
  3. 模型文件存在：
       · Applio 基座：contentvec（pytorch_model.bin + config.json）、rmvpe.pt
       · 至少一个 RVC v2 音色（models\\rvc\\<名字>.pth [+ .index]）
  4. **真实加载一次 RVC 引擎**并跑 2 个 200ms 块，量每块耗时（< 200ms 才算实时有余量）
  5. 服务依赖可导入（fastapi / uvicorn）

退出码：0 全部通过；1 有失败项。
对应文档：缺什么模型、从哪下 → requirement.md
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 与运行时一致：必须在 import numpy / torch 之前设线程环境变量（见 core/perf.py）
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return ok


def _ver(mod) -> str:
    return str(getattr(mod, "__version__", "?"))


def main() -> int:
    print(f"python {sys.version.split()[0]} @ {sys.executable}")
    print(f"项目根 {ROOT}")

    # 1) 依赖
    deps = [
        ("numpy", None), ("scipy", None), ("torch", None), ("torchaudio", None),
        ("faiss", "faiss-cpu"), ("librosa", None), ("soxr", None), ("soundfile", None),
        ("sounddevice", "sounddevice"), ("transformers", None), ("einops", None),
        ("torchcrepe", None), ("torchfcpe", None), ("onnxruntime", None),
        ("fastapi", None), ("uvicorn", None), ("comtypes", None), ("pycaw", None),
        ("psutil", None),
    ]
    missing = []
    for modname, pipname in deps:
        try:
            mod = __import__(modname)
            print(f"  [dep] {modname:<14} {_ver(mod)}")
        except Exception as e:  # noqa: BLE001
            missing.append(pipname or modname)
            print(f"  [dep] {modname:<14} 导入失败: {e}")
    check("核心依赖可导入", not missing,
          "全部可用" if not missing else "缺: " + ", ".join(missing) + " → 跑 install_env.bat")

    # 可选依赖：降噪（缺了只是不能开 denoise=dpdfnet/gtcrn）
    try:
        import sherpa_onnx  # noqa: F401
        print(f"  [opt] sherpa_onnx   {_ver(sherpa_onnx)}")
    except Exception as e:  # noqa: BLE001
        print(f"  [opt] sherpa_onnx   未装（降噪不可用，不影响变声）: {e}")

    # 2) CUDA
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        dev = torch.cuda.get_device_name(0) if cuda else ""
        check("CUDA 可用（GPU 版 torch）", cuda,
              f"{torch.__version__} · {dev}" if cuda else
              f"{torch.__version__}（cpu 版！请按 requirement.md / install_env.bat 装 cu128 版）")
    except Exception as e:  # noqa: BLE001
        check("CUDA 可用（GPU 版 torch）", False, str(e))
        cuda = False

    # 3) 模型文件
    cv_bin = ROOT / "applio_src" / "rvc" / "models" / "embedders" / "contentvec" / "pytorch_model.bin"
    cv_cfg = ROOT / "applio_src" / "rvc" / "models" / "embedders" / "contentvec" / "config.json"
    rmvpe = ROOT / "applio_src" / "rvc" / "models" / "predictors" / "rmvpe.pt"
    for name, p, min_size in (
        ("Applio contentvec 权重", cv_bin, 100 * 1024 * 1024),
        ("Applio contentvec 配置", cv_cfg, 100),
        ("Applio RMVPE 音高模型", rmvpe, 100 * 1024 * 1024),
    ):
        ok = p.is_file() and p.stat().st_size >= min_size
        check(name, ok, f"{p.relative_to(ROOT)} · "
              f"{(round(p.stat().st_size / 1024 / 1024, 1) if p.is_file() else 0)} MB"
              + ("" if ok else "（缺 → 见 requirement.md §1）"))

    # 音色：至少一个 .pth
    try:
        from core import models as models_mod
        voices = models_mod.discover(max_age=1)
    except Exception as e:  # noqa: BLE001
        voices = []
        print("  [voice] discover 失败:", e)
    check("至少一个 RVC 音色模型", bool(voices),
          ", ".join(f"{v['name']}({v.get('sample_rate', '?')}Hz)" for v in voices[:8])
          if voices else "models\\rvc\\ 下没有 .pth → 见 requirement.md §2")
    for v in voices[:8]:
        print(f"  [voice] {v['name']:<12} pth={round(v['size_pth']/1e6, 1)} MB "
              f"index={round(v['size_index']/1e6, 1)} MB  license={v.get('license', '?')}")

    # 可选：降噪模型
    for name, fn in (("降噪 DPDFNet(48k)", "dpdfnet2_48khz_hr.onnx"), ("降噪 GTCRN(16k)", "gtcrn_simple.onnx")):
        p = ROOT / "models" / "denoise" / fn
        print(f"  [opt] {name}: {'有' if p.is_file() else '无（denoise 开不了这一档）'}"
              f" · {round(p.stat().st_size / 1e6, 2) if p.is_file() else 0} MB")

    # 4) 真实加载引擎跑 2 块
    if cuda and voices and cv_bin.is_file() and rmvpe.is_file():
        try:
            from rvc_rt import RVCRealtime
            v = voices[0]
            t0 = time.time()
            rtc = RVCRealtime(v["pth"], v.get("index", ""), device="cuda", ctx_sec=0.1,
                              index_rate=0.75, pitch=0, x_pad=0.1)
            load_ms = (time.time() - t0) * 1000
            import numpy as np
            block = (np.random.default_rng(0).standard_normal(3200) * 0.05).astype(np.float32)
            for _ in range(3):          # 预热：CUDA 内核懒初始化 + cuDNN 选算法，头几块不算数
                out = rtc.process(block)
            ts = []
            for _ in range(6):
                t1 = time.perf_counter()
                out = rtc.process(block)
                ts.append((time.perf_counter() - t1) * 1000)
            ts.sort()
            per = ts[len(ts) // 2]      # 中位数
            check("RVC 引擎加载并推理", True,
                  f"{v['name']} 加载 {load_ms:.0f} ms · 200ms 块稳态 {per:.1f} ms/块（中位）· 输出 {len(out)} 样本")
            check("实时有余量（稳态 < 200ms/块）", per < 200,
                  f"RTF {200 / per:.2f}（= 200ms 块长 / 每块耗时，>1 才跟得上实时）")
            del rtc
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check("RVC 引擎加载并推理", False, f"{type(e).__name__}: {e}")
    else:
        check("RVC 引擎加载并推理", False, "跳过（CUDA / 模型未就绪，先处理上面 FAIL 项）")

    # 5) 服务依赖
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
        check("HTTP 服务依赖（fastapi / uvicorn）", True, f"fastapi {fastapi.__version__} · uvicorn {uvicorn.__version__}")
    except Exception as e:  # noqa: BLE001
        check("HTTP 服务依赖（fastapi / uvicorn）", False, str(e))

    failed = [n for n, ok, _ in results if not ok]
    print("\n=== 自检结果 ===")
    print(f"通过 {len(results) - len(failed)}/{len(results)}")
    if failed:
        print("失败项: " + ", ".join(failed))
        print("缺模型 → 看 requirement.md；缺依赖 → 跑 install_env.bat")
        return 1
    print("全部通过。启动服务：双击 启动变声服务.bat  （或 .venv\\Scripts\\python.exe server\\app.py --port 14101 --open）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
