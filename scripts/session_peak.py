#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 Windows 音频会话峰值表（IAudioMeterInformation）确认「声音真的送到了端点」。

为什么需要它：
    Voicemeeter 那条链路可以录回来验证（有回环）。
    换成「系统默认播放设备」（SPDIF / 真实音箱）后**没有录回环**，
    只能靠两件事判断：
        ① 端点会话峰值 > 0  → Windows 音频引擎确实把样本送到了该端点
        ② 使用者的耳朵       → 物理上听得到

    注意：①只证明「端点接收到了」，**不能**证明「扬声器响了」——
    S/PDIF 光口没插光纤时，峰值照样是有的，光纤那头却是静音。
    所以最终验收还是耳朵。

用法：
    python session_peak.py            # 打印当前所有音频会话
    python session_peak.py --mine     # 只看本进程
"""
import os
import sys

WIN_STATE = {0: "Inactive", 1: "Active", 2: "Inactive"}  # AudioSessionState


def _proc_name(pid):
    for mod in ("psutil",):
        try:
            import psutil
            return psutil.Process(pid).name()
        except Exception:
            pass
    return ""


def session_states():
    """返回 [(pid, 进程名, 状态, 峰值0~1)]

    坑（实测）：**峰值不可信**。本机 SPDIF 端点没有硬件音量节点，
    IAudioMeterInformation 恒返回 0.0（WASAPI / MME 都试过），
    照峰值判断「声音有没有送到端点」会误报失败。
    可靠的是**会话状态**（1=Active）和**阻塞写耗时**（见 voice_changer_rt.py 的 selftest_default）。
    """
    from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

    sessions = AudioUtilities.GetAllSessions()
    out = []
    for s in sessions:
        try:
            pid = int(s.ProcessId)
            state = int(s.State)
            try:
                meter = s._ctl.QueryInterface(IAudioMeterInformation)
                peak = float(meter.GetPeakValue())
            except Exception:
                peak = -1.0
        except Exception:
            continue
        out.append((pid, _proc_name(pid), state, peak))
    return out


def session_peaks():
    """兼容别名。"""
    return session_states()


def default_render_endpoint_name():
    """Windows 默认播放端点的友好名（跨 API 校验用）。"""
    try:
        from pycaw.pycaw import AudioUtilities
        return AudioUtilities.GetSpeakers().FriendlyName
    except Exception:
        return ""


def report(mine_only=False):
    rows = session_peaks()
    mine = os.getpid()
    print(f"{'pid':>7}  {'peak':>8}  {'状态':<10} 进程")
    for pid, name, state, peak in rows:
        if mine_only and pid != mine:
            continue
        print(f"{pid:>7}  {peak:>8.5f}  {WIN_STATE.get(state, state):<10} "
              f"{name or '(未知)'}{'  ← 本进程' if pid == mine else ''}")
    return rows


if __name__ == "__main__":
    if "--mine" in sys.argv:
        report(mine_only=True)
    else:
        report()
    print("\nWindows 默认播放端点:", default_render_endpoint_name() or "(读不到)")
