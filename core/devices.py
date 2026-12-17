# -*- coding: utf-8 -*-
"""设备枚举与解析：把「输入/输出设备」这层从 CLI 工具里抽出来。

坑（都实测过）：
1. 同一个物理设备在列表里有多条**同名但不同 host API** 的条目，
   采样率还不一样（SPDIF 输出：MME=44100 / DirectSound=44100 / WASAPI=96000）。
   不指定 API 会随机挑到不通的那条。
2. PortAudio 的名字会被截断（MME 'SPDIF 输出 (Sound Blaster X-Fi Su'
   vs WASAPI 'SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)'),
   比名字必须允许前缀相同。
3. Windows 默认播放端点的**混音率是 96000**，而 MME 那条设备条目是 44100。
   走 MME 播 44.1k，Windows 端点还要做一次 44.1k→96k 重采样。
4. Voicemeeter 这类虚拟声卡必须用**设备原生 8 声道**，单/双声道送不进去；
   真实播放端点用 2 声道最稳（S/PDIF 本身就是双声道 PCM）。
"""
DEFAULT_TOKENS = {"default", "系统默认", "默认设备", "默认", "sysdefault"}

API_NAMES = {0: "MME", 1: "DirectSound", 2: "WASAPI", 3: "WDM-KS"}


def _same_dev_name(a, b):
    """同名判定（容忍 PortAudio 的截断名）。"""
    a = (a or "").lower()
    b = (b or "").lower()
    return a == b or a.startswith(b) or b.startswith(a)


def list_devices():
    """返回设备清单（纯数据，给 Web UI 用）。"""
    import sounddevice as sd
    devs = sd.query_devices()
    hosts = sd.query_hostapis()
    items = []
    for i, d in enumerate(devs):
        items.append({
            "index": i,
            "name": d["name"],
            "api": int(d["hostapi"]),
            "api_name": hosts[d["hostapi"]]["name"] if d["hostapi"] < len(hosts) else "?",
            "max_input": int(d["max_input_channels"]),
            "max_output": int(d["max_output_channels"]),
            "samplerate": int(d["default_samplerate"]),
        })
    di = sd.query_devices(kind="input")
    do = sd.query_devices(kind="output")
    return {
        "devices": items,
        "default_input": int(di["index"]),
        "default_output": int(do["index"]),
        "default_input_name": di["name"],
        "default_output_name": do["name"],
    }


def find_device(name_sub, kind, api=None):
    """按名称子串 + host API 找设备 → (索引, 候选列表)。

    api 传 None 或负数 = 不按 host API 过滤。
    """
    import sounddevice as sd
    devs = sd.query_devices()
    cands = []
    for i, d in enumerate(devs):
        if kind == "in" and d["max_input_channels"] < 1:
            continue
        if kind == "out" and d["max_output_channels"] < 1:
            continue
        if api is not None and api >= 0 and d["hostapi"] != api:
            continue
        cands.append((i, d))
    hits = [(i, d) for i, d in cands if name_sub.lower() in d["name"].lower()]
    if not hits:
        raise FileNotFoundError(
            f"找不到设备「{name_sub}」(api={api})。可用设备：\n" +
            "\n".join(f"  {i:>3}  api={d['hostapi']}  {d['name']}" for i, d in cands))
    return hits[0][0], hits


def resolve_device(spec, kind, api=None):
    """把设备名解析成 (索引, 候选列表, 设备字典)。

    spec 支持：
      1. 名称子串："Web Camera" / "Voicemeeter Input"
      2. "default"：系统默认设备（输入=默认麦克风，输出=默认播放设备）
      3. 空字符串：仅输入端 → 默认麦克风
    """
    import sounddevice as sd
    devs = sd.query_devices()
    spec = (spec or "").strip()

    if spec.lower() in DEFAULT_TOKENS:
        skind = "input" if kind == "in" else "output"
        d = sd.query_devices(kind=skind)
        idx = d["index"]
        dev = devs[idx]
        cands = [(idx, dev)]
        # 指定了 host API 就改用同名的那一条（如 --api 2 = WASAPI）
        if api is not None and api >= 0 and dev["hostapi"] != api:
            for i, dd in enumerate(devs):
                if dd["hostapi"] != api or not _same_dev_name(dd["name"], dev["name"]):
                    continue
                if kind == "in" and dd["max_input_channels"] < 1:
                    continue
                if kind == "out" and dd["max_output_channels"] < 1:
                    continue
                cands = [(i, dd), (idx, dev)]
                idx, dev = i, dd
                break
        for i, dd in enumerate(devs):
            if i == idx or dd["hostapi"] != dev["hostapi"]:
                continue
            if not _same_dev_name(dd["name"], dev["name"]):
                continue
            if kind == "in" and dd["max_input_channels"] < 1:
                continue
            if kind == "out" and dd["max_output_channels"] < 1:
                continue
            cands.append((i, dd))
        return idx, cands, dev

    if not spec:
        if kind != "in":
            raise ValueError("输出端必须给设备名或 default")
        d = sd.query_devices(kind="input")
        idx = d["index"]
        return idx, [(idx, devs[idx])], devs[idx]

    idx, cands = find_device(spec, kind, api)
    return idx, cands, devs[idx]


def pick_out_channels(dev, override=0):
    """选输出声道数（0 = 自动）。"""
    if override > 0:
        return max(1, min(int(override), int(dev["max_output_channels"])))
    name = dev["name"].lower()
    if "voicemeeter" in name or "vb-audio" in name:
        return int(dev["max_output_channels"])
    return max(1, min(2, int(dev["max_output_channels"])))


def default_output_endpoint_name():
    """Windows 默认播放端点的友好名（跨 API 校验用）。"""
    try:
        from pycaw.pycaw import AudioUtilities
        return AudioUtilities.GetSpeakers().FriendlyName
    except Exception:
        return ""
