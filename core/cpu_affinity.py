# -*- coding: utf-8 -*-
"""把实时音频线程钉到「性能核(P-core)」上（Intel 大小核混合 CPU）。

2026-12-17 实测（i5-13600，6 P-core = CPU0..11，8 E-core = CPU12..19）：
  · 同一份 DPDFNet 48k 流式降噪，钉在 P 核：57–62 ms / 200 ms 块
  · 钉在 E 核（Gracemont 向量单元只有 128 bit，AVX2 拆成两条）：145–168 ms / 200 ms 块
  · 服务进程不钉核时，Windows 调度器（Thread Director）常把普通优先级的工作线程
    放到 E 核 → 服务里 avg_den 110–150 ms（不是进程本身慢，是落在 E 核上了）
  · 实测「钉住」之后如果又来一次整进程亲和性改动 / 首次 CUDA 预热风暴，
    线程可能被挪走 → 所以每个块开头再调一次 repin_current_thread()（幂等、微秒级）

做法：启动实时线程时调用 pin_current_thread_to_p_cores()，之后每块 repin。
  只在检测到「混合核（存在不同 EfficiencyClass）」时才动作；纯 P 核 / 纯 E 核机器
  直接返回空操作。失败一律静默（返回 None），不影响主链路。
  可用环境变量 VOICE_PIN_PCORES=0 关掉。
"""
import ctypes
import os
import sys

RelationProcessorCore = 0


class _GROUP_AFFINITY(ctypes.Structure):
    _fields_ = [("Mask", ctypes.c_size_t),
                ("Group", ctypes.c_ushort),
                ("Reserved", ctypes.c_ushort * 3)]


class _PROCESSOR_RELATIONSHIP(ctypes.Structure):
    _fields_ = [("Flags", ctypes.c_ubyte),
                ("EfficiencyClass", ctypes.c_ubyte),
                ("Reserved", ctypes.c_ubyte * 20),
                ("GroupCount", ctypes.c_ushort),
                ("GroupMask", _GROUP_AFFINITY * 1)]


_CACHE = {"queried": False}
_PIN = {}     # 已成功绑定时的 {"mask", "set", "get"}


def _p_core_mask():
    """返回 ('mask', 掩码, P 核数, E 核数) / ('uniform', None, 核数, 核数) / ('na', None, 0, 0)。"""
    if sys.platform != "win32":
        return "na", None, 0, 0
    try:
        k32 = ctypes.windll.kernel32
        fn = k32.GetLogicalProcessorInformationEx
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        fn.restype = ctypes.c_int
        need = ctypes.c_uint32(0)
        fn(RelationProcessorCore, None, ctypes.byref(need))
        if need.value == 0:
            return "na", None, 0, 0
        buf = (ctypes.c_ubyte * need.value)()
        if not fn(RelationProcessorCore, buf, ctypes.byref(need)):
            return "na", None, 0, 0
        off, n = 0, need.value
        cores = []  # (EfficiencyClass, mask)
        while off < n:
            rel = ctypes.c_uint.from_buffer(buf, off).value
            size = ctypes.c_uint.from_buffer(buf, off + 4).value
            if size <= 0:
                break
            if rel == RelationProcessorCore:
                pr = _PROCESSOR_RELATIONSHIP.from_buffer(buf, off + 8)
                cores.append((int(pr.EfficiencyClass), int(pr.GroupMask[0].Mask)))
            off += size
        if not cores:
            return "na", None, 0, 0
        classes = sorted({c for c, _ in cores})
        if len(classes) < 2:
            return "uniform", None, len(cores), len(cores)
        # 本机实测（i5-13600，Win11 26100）：P 核（带 SMT，flags=1）= EfficiencyClass 1，
        # E 核（无 SMT，flags=0）= EfficiencyClass 0 → 取最大的一档为性能核。
        best = classes[-1]
        pmask = 0
        n_p = 0
        for c, m in cores:
            if c == best:
                pmask |= m
                n_p += 1
        return "mask", pmask, n_p, len(cores) - n_p
    except Exception:  # noqa: BLE001
        return "na", None, 0, 0


def _query_once():
    if not _CACHE["queried"]:
        kind, mask, nP, nE = _p_core_mask()
        _CACHE.update({"queried": True, "kind": kind, "mask": mask,
                       "p_cores": nP, "e_cores": nE})
    return _CACHE


def pin_current_thread_to_p_cores(log=True):
    """把调用线程钉到性能核上。返回 info dict（没做任何事也返回，含 applied 字段）。"""
    info = {"applied": False}
    if os.environ.get("VOICE_PIN_PCORES", "1").strip().lower() in ("0", "off", "false", "no"):
        info["reason"] = "disabled"
        return info
    if sys.platform != "win32":
        info["reason"] = "not-windows"
        return info
    c = _query_once()
    info.update({"kind": c["kind"], "p_cores": c["p_cores"], "e_cores": c["e_cores"]})
    if c["kind"] != "mask" or not c["mask"]:
        info["reason"] = c["kind"]
        return info
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetThreadAffinityMask.restype = ctypes.c_size_t
        old = k32.SetThreadAffinityMask(ctypes.c_void_p(k32.GetCurrentThread()),
                                        ctypes.c_size_t(c["mask"]))
        if old == 0:
            info["reason"] = "SetThreadAffinityMask failed"
            return info
        _PIN.update({"mask": c["mask"], "set": k32.SetThreadAffinityMask,
                     "get": k32.GetCurrentThread})
        info.update({"applied": True, "mask": c["mask"]})
        if log:
            print("[CPU 绑定] 当前线程钉到性能核: mask=0x%X（P 核 %d 个 / E 核 %d 个）"
                  % (c["mask"], c["p_cores"], c["e_cores"]), flush=True)
    except Exception as e:  # noqa: BLE001
        info["reason"] = str(e)
    return info


def repin_current_thread():
    """每块开头调用：确保当前线程还钉在性能核掩码上。幂等；没初始化/非混合核时是空操作。"""
    p = _PIN
    if not p:
        return False
    try:
        p["set"](ctypes.c_void_p(p["get"]()), ctypes.c_size_t(p["mask"]))
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    print("query:", _p_core_mask())
    print("pin:", pin_current_thread_to_p_cores())
    print("repin:", repin_current_thread())
