#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实时变声器：麦克风 → RVC v2（GPU）→ 虚拟声卡 → 聊天软件。

链路说明：
    [物理麦克风] --WASAPI--> sounddevice 采集 --16k 重采样--> RVC 实时引擎
        --40k 输出--> 重采样到 48k --WASAPI--> [Voicemeeter VAIO Input]
        --Voicemeeter 路由--> [Voicemeeter VAIO Output] --被聊天软件当作麦克风-->

用法:
  python voice_changer_rt.py --engine rvc --input "麦克风 (Sound Blaster X-Fi Surround 5.1 Pro)" \
                             --output "Voicemeeter Input (VB-Audio Voicemeeter VAIO)"
  python voice_changer_rt.py --list-devices
  python voice_changer_rt.py --engine llvc ...

只做本地推理，不连任何云端 API。
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ---------------- 设备枚举 ----------------
def list_devices():
    import sounddevice as sd
    print(f"{'idx':>4}  {'in':>3} {'out':>3}  {'sr':>7}  name")
    for i, d in enumerate(sd.query_devices()):
        print(f"{i:>4}  {d['max_input_channels']:>3} {d['max_output_channels']:>3}  "
              f"{d['default_samplerate']:>7.0f}  {d['name']}")
    print("\n--- 默认输入/输出 ---")
    print("输入:", sd.query_devices(kind="input")["name"])
    print("输出:", sd.query_devices(kind="output")["name"])


def find_device(name_sub, kind, api=None):
    """按名称子串 + host API 找设备。

    坑（实测）：同一个 Voicemeeter 设备在设备列表里有**三条**同名条目，
    分属不同 host API：
        api=0 MME            : [22] 'Voicemeeter Input (VB-Audio Voi'      ← 本机实测通
        api=1 DirectSound   : [51] 'Voicemeeter Input (VB-Audio Voicemeeter VAIO)'  ← 不通
        api=2 WASAPI
        api=3 WDM-KS        : [97] 'Output (Voicemeeter Point 6)' 等
    同名条目不指定 api 会随机挑到不通的那条 → 表现为「变声器在跑但聊天那边没声音」。
    所以默认 **api=0 (MME)**，可用 --api 改。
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
        print(f"[错误] 找不到设备「{name_sub}」(api={api})。可用设备：")
        for i, d in cands:
            print(f"  {i:>3}  api={d['hostapi']}  {d['name']}")
        sys.exit(1)
    if len(hits) > 1:
        print(f"[提示] 「{name_sub}」匹配到 {len(hits)} 个（api={api}），"
              f"取 [{hits[0][0]}] {hits[0][1]['name']}")
    return hits[0][0], hits


DEFAULT_TOKENS = {"default", "系统默认", "默认设备", "默认", "sysdefault"}


def _same_dev_name(a, b):
    """同名判定（要容忍 PortAudio 的截断名）。

    坑：同一物理设备在不同 API 下，PortAudio 里的名字长度不一样：
        [16] 'SPDIF 输出 (Sound Blaster X-Fi Su'      ← MME，被截断
        [65] 'SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)'  ← WASAPI，完整
    所以不能只比全名，要允许前缀相同。
    """
    a = (a or "").lower()
    b = (b or "").lower()
    return a == b or a.startswith(b) or b.startswith(a)


def resolve_device(spec, kind, api=None):
    """把 --input / --output 的值解析成 (索引, 候选列表, 设备字典)。

    支持三种写法：
      1. 名称子串：  "Web Camera" / "Voicemeeter Input"
      2. "default"： 系统默认设备（输入=默认麦克风，输出=默认播放设备）
      3. 空字符串：  仅输入端 → 默认麦克风（历史行为）

    「系统默认」的坑：
      - PortAudio 认的 default 未必等于 Windows 设置里那个端点。
        本机实测两者一致（都是「SPDIF 输出 (Sound Blaster X-Fi Surround 5.1 Pro)」），
        但启动时仍会把两边的名字都打印出来，方便使用者核对。
      - 同一物理设备在列表里有多条不同 API 的同名条目
        （SPDIF 输出有 MME / DirectSound / WASAPI 三条，采样率还不一样：
        MME=44100、DirectSound=44100、WASAPI=96000）。
        所以「默认设备」固定用 PortAudio 给的那一条，同名的其它 API 条目
        只作后备（采样率不一致 → 不作后备，避免音高错乱）。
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
        # 指定了 host API（--api 2 = WASAPI 等）就改用同名的那一条。
        # 坑：同一物理设备在不同 API 下的**采样率不一样**：
        #     SPDIF 输出 → MME=44100、DirectSound=44100、WASAPI=96000。
        #     Windows 默认端点的混音率是 **96000**（本机实测），
        #     用 MME 44.1k 播 → Windows 端点要做 44.1k→96k 重采样，
        #     既多一道 SRC 也多一段缓冲延迟；走 WASAPI 直接按 96k 送更干净。
        if api is not None and api >= 0 and dev["hostapi"] != api:
            for i, dd in enumerate(devs):
                if dd["hostapi"] != api or not _same_dev_name(dd["name"], dev["name"]):
                    continue
                if kind == "in" and dd["max_input_channels"] < 1:
                    continue
                if kind == "out" and dd["max_output_channels"] < 1:
                    continue
                cands = [(i, dd)] + [(idx, dev)]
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
            sys.exit("[错误] 输出端必须给设备名或 default")
        d = sd.query_devices(kind="input")
        idx = d["index"]
        return idx, [(idx, devs[idx])], devs[idx]

    idx, cands = find_device(spec, kind, api)
    return idx, cands, devs[idx]


CONF_PATH = os.path.join(ROOT, "voice_changer.conf")


def load_conf():
    """读 voice_changer.conf（音色/变调等偏好）。

    格式就是 key=value，# 开头是注释。命令行显式给的参数优先于这里。
    """
    d = {}
    if os.path.exists(CONF_PATH):
        with open(CONF_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def list_models():
    """列出可用音色模型（models\\rvc\\ 与 models\\rvc\\candidates\\ 下）。"""
    base = os.path.join(ROOT, "models", "rvc")
    print("可用音色模型：")
    rows = []
    for d in (base, os.path.join(base, "candidates")):
        if not os.path.isdir(d):
            continue
        for entry in sorted(os.listdir(d)):
            # 主目录里是 <名字>.pth / <名字>.index；candidates 里是 <名字>/<名字>.pth
            if entry.lower().endswith(".pth"):
                name = entry[:-4]
                p = os.path.join(d, entry)
                i2 = os.path.join(d, name + ".index")
            else:
                p = os.path.join(d, entry, entry + ".pth")
                i2 = os.path.join(d, entry, entry + ".index")
            if not os.path.exists(p):
                continue
            rows.append((entry if entry.lower().endswith(".pth") else
                         os.path.basename(os.path.dirname(p)),
                         os.path.getsize(p),
                         os.path.getsize(i2) if os.path.exists(i2) else 0,
                         "candidates" if "candidates" in d else "主目录"))
    for name, sp, si, where in rows:
        print(f"  {name:<14} pth={sp/1e6:7.1f}MB  index={si/1e6:7.1f}MB  [{where}]")
    if not rows:
        print("  (没找到)")


def resolve_model(name):
    """把音色名解析成 (模型 pth 路径, index 路径)。"""
    name = (name or "dafeiyu").strip()
    base = os.path.join(ROOT, "models", "rvc")
    for p in (os.path.join(base, name + ".pth"),
              os.path.join(base, "candidates", name, name + ".pth")):
        if os.path.exists(p):
            idx = p[:-4] + ".index"
            return p, (idx if os.path.exists(idx) else "")
    print(f"[错误] 找不到音色模型「{name}」。用 --list-models 看可用的。")
    sys.exit(1)


def pick_out_channels(dev, override=0):
    """选输出声道数。

    坑：Voicemeeter 这类虚拟声卡必须用**设备原生 8 声道**，
    单声道/双声道送不进去（实测）。
    而真实播放端点（S/PDIF 光口、5.1 音箱）用 2 声道最稳：
    S/PDIF 本身就是双声道 PCM，硬塞 6 声道可能被驱动丢成静音。
    """
    if override > 0:
        return max(1, min(int(override), int(dev["max_output_channels"])))
    name = dev["name"].lower()
    if "voicemeeter" in name or "vb-audio" in name:
        return int(dev["max_output_channels"])
    return max(1, min(2, int(dev["max_output_channels"])))


# ---------------- 重采样 ----------------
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


# ---------------- 输出环形缓冲 ----------------
class _RingBuffer:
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

    def write(self, data):
        data = np.asarray(data, dtype=np.float32).reshape(-1)
        n = len(data)
        if n >= self.cap:
            # 只保留最后 cap 个
            data = data[-self.cap:]
            n = self.cap
        # 覆盖最旧数据（满时）
        if self.size + n > self.cap:
            drop = self.size + n - self.cap
            self.rpos = (self.rpos + drop) % self.cap
            self.size -= drop
        idx = (self.wpos + np.arange(n)) % self.cap
        self.buf[idx] = data
        self.wpos = (self.wpos + n) % self.cap
        self.size += n

    def read(self, out):
        """读入 out 数组，返回实际读到的样本数。"""
        need = len(out)
        n = min(need, self.size)
        if n <= 0:
            return 0
        idx = (self.rpos + np.arange(n)) % self.cap
        out[:n] = self.buf[idx]
        if n < need:
            out[n:] = 0
        self.rpos = (self.rpos + n) % self.cap
        self.size -= n
        return n


# ---------------- 引擎 ----------------
class PassthroughEngine:
    """直通引擎：不加载模型，麦克风直接送到输出。

    用途：**分辨延迟是谁造成的**。
    变声器整条链路（采集块 + RVC 推理 + 重采样 + 声卡）里，
    直通模式只剩下「声卡 + Windows 播放链」这一段。
    直通也慢 → 是输出链路/声卡的锅；直通快 → 是变声处理段的锅。
    """

    name = "直通（不加载模型）"

    def __init__(self, in_sr):
        self.in_sr = in_sr
        self.out_sr = in_sr

    def process(self, x):
        return x


class RvcEngine:
    name = "RVC v2 (Applio, 本地 GPU)"

    def __init__(self, args):
        sys.path.insert(0, HERE)
        from rvc_rt import RVCRealtime
        model_pth, index_path = resolve_model(args.model)
        self.model_name = os.path.basename(model_pth)[:-4]
        self.rt = RVCRealtime(
            model_pth, index_path,
            device=args.device, ctx_sec=args.ctx, index_rate=args.index_rate,
            pitch=args.pitch,
        )
        self.in_sr = 16000
        self.out_sr = self.rt.tgt_sr

    def process(self, x):
        return self.rt.process(x)


class LlvcEngine:
    name = "LLVC (本地 GPU, any-to-one)"

    def __init__(self, args):
        llvc = os.path.join(ROOT, "llvc_src")
        sys.path.insert(0, llvc)
        os.chdir(llvc)
        import json
        import torch
        from model import Net
        cfg = json.load(open(os.path.join(llvc, "experiments", "llvc", "config.json")))
        self.model = Net(**cfg["model_params"])
        sd = torch.load(os.path.join(llvc, "llvc_models", "models", "checkpoints",
                                     "llvc", "G_500000.pth"),
                        map_location="cpu", weights_only=False)["model"]
        self.model.load_state_dict(sd)
        self.device = args.device
        self.model.eval().to(self.device)
        self.sr = cfg["data"]["sr"]
        self.L = self.model.L
        self.chunk = self.model.dec_chunk_size * self.L
        self.in_sr = self.sr
        self.out_sr = self.sr
        self.enc_buf = self.dec_buf = self.out_buf = None
        self.conv_ctx = None
        self.hist = np.zeros(0, dtype=np.float32)

    def process(self, x):
        import torch
        self.hist = np.concatenate([self.hist, x]) if self.hist.size else x.copy()
        need = self.chunk
        if self.hist.size < need + 2 * self.L:
            return np.zeros(0, dtype=np.float32)
        front = self.hist[-(2 * self.L):]
        chunk = self.hist[-need:]
        self.hist = np.concatenate([front, chunk])
        if self.enc_buf is None:
            # 坑：必须用带索引的设备（如 cuda:0）。
            # torch.device('cuda') 与 'cuda:0' 在 cat 时不被视为同一设备 →
            # RuntimeError: Expected all tensors to be on the same device
            dev = torch.device(self.device)
            if dev.type == "cuda" and dev.index is None:
                dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            self.enc_buf, self.dec_buf, self.out_buf = self.model.init_buffers(1, dev)
            if hasattr(self.model, "convnet_pre"):
                self.conv_ctx = self.model.convnet_pre.init_ctx_buf(1, dev)
        feed = np.concatenate([front, chunk])
        with torch.inference_mode():
            out, self.enc_buf, self.dec_buf, self.out_buf, self.conv_ctx = \
                self.model(torch.from_numpy(feed).float().view(1, 1, -1),
                           self.enc_buf, self.dec_buf, self.out_buf,
                           self.conv_ctx, pad=(not self.model.lookahead))
        out = out.squeeze().cpu().numpy().astype(np.float32)
        return out[-need:]


# ---------------- 主程序 ----------------
def selftest(args):
    """通路自检。

    两种设备类型走两条不同的自检：
      A. 虚拟声卡（Voicemeeter）：播 1kHz 试音并从 chat-mic 录回来验证，
         这条通了，聊天软件选 chat-mic 就能听到变声后的声音。
      B. 真实/系统默认播放设备（SPDIF、音箱…）：**没有录回环**，
         改验「①麦克风能采到信号 ②输出端点能打开并接收样本
         （Windows 音频会话峰值 > 0）」。物理上听不听得到要靠耳朵。
    """
    out_idx, out_cands, out_dev = resolve_device(args.output, "out", args.api)
    # 备选设备必须与主候选同采样率 —— 重采样器(to_out)是按 play_sr 建的，
    # 采样率不同的备选直接打不开（之前 96k 主设备 + 44.1k 备选就会失败）
    out_cands = [(i, d) for i, d in out_cands
                 if int(d["default_samplerate"]) == int(out_dev["default_samplerate"])]
    name = out_dev["name"].lower()
    if "voicemeeter" in name or "vb-audio" in name:
        return selftest_loopback(args, out_idx, out_dev)
    return selftest_default(args, out_idx, out_dev)


def selftest_default(args, out_idx, out_dev):
    """系统默认设备模式的自检：麦克风电平 + 输出端点是否真的在消费样本。

    坑（实测）：**不能**用「Windows 音频会话峰值」判断声音有没有送到端点。
    本机 SPDIF 端点没有硬件音量节点，IAudioMeterInformation 恒返回 0.0
    （WASAPI/MME 都试过，全部为 0），照那个判会误报「没声音」。

    改用一个可靠信号：
      **写满一整秒音频耗时 ≈ 1 秒** —— PortAudio 的阻塞写会被设备时钟
      顶回来，设备真在按实时速率消费样本；设备不收的话会立刻返回。

    会话状态只能当参考：实测 WASAPI 流状态 = Active(1)，
    但 MME 流恒为 Inactive(0)（MME 不走 WASAPI 会话管理），
    所以本机默认设备（MME）下不能拿它判成败。

    注意：这两条只证明「端点收到并消费了」，
    **不能**证明「扬声器响了」——S/PDIF 光口没插光纤时照样全绿。
    物理验收还是耳朵。
    """
    import sounddevice as sd
    sys.path.insert(0, HERE)
    from session_peak import session_states, default_render_endpoint_name

    in_idx, in_cands, in_dev = resolve_device(args.input, "in", args.input_api)
    cap_sr = int(in_dev["default_samplerate"])
    osr = int(out_dev["default_samplerate"])
    och = pick_out_channels(out_dev, args.out_channels)

    print(f"[自检] Windows 默认播放端点: {default_render_endpoint_name() or '(读不到)'}")
    print(f"[自检] 输入: [{in_idx}] {in_dev['name']} api={in_dev['hostapi']} {cap_sr}Hz")
    print(f"[自检] 输出: [{out_idx}] {out_dev['name']} api={out_dev['hostapi']} "
          f"{osr}Hz {och}ch")

    # ① 麦克风能不能采到信号
    cap = int(cap_sr * 2.5)
    buf = np.zeros((cap, 1), dtype=np.float32)
    pos = [0]

    def cb(indata, frames, t, st):
        n = min(frames, cap - pos[0])
        if n > 0:
            buf[pos[0]:pos[0] + n, 0] = indata[:n, 0]
            pos[0] += n

    rec = sd.InputStream(device=in_idx, channels=1, samplerate=cap_sr,
                         dtype="float32", callback=cb, blocksize=1024)
    with rec:
        rec.start()
        time.sleep(0.2)
        # ② 输出端点：写 1 秒极低音量的 1kHz，看写耗时是不是≈1 秒
        n = int(osr * 1.0)
        tt = np.arange(n) / osr
        tone = (0.02 * np.sin(2 * np.pi * 1000.0 * tt)).astype(np.float32)
        data = np.stack([tone] * och, axis=1) if och >= 2 else tone[:, None]
        out = sd.OutputStream(device=out_idx, channels=och, samplerate=osr,
                              dtype="float32", blocksize=1024)
        state_active = False
        write_dt = -1.0
        with out:
            out.start()
            t0 = time.time()
            out.write(data)
            write_dt = time.time() - t0
            time.sleep(0.2)
            for pid, pname, stt, peak in session_states():
                if pid == os.getpid() and stt == 1:
                    state_active = True
            out.write(np.zeros((int(osr * 0.2), och), dtype=np.float32))
        time.sleep(0.3)

    b = buf[:pos[0], 0]
    rms = float(np.sqrt(np.mean(b ** 2))) if b.size else 0.0
    ratio = write_dt / 1.0 if write_dt > 0 else 0.0
    print(f"[自检] 麦克风 rms={rms:.5f}（对着麦克风说话应该 > 0.001）")
    print(f"[自检] 输出端点消费速率: 写 1.000s 音频耗时 {write_dt:.3f}s "
          f"(≈1.0 表示设备按实时速率收下了)")
    print(f"[自检] 本进程音频会话: {'Active（Windows 已建活动会话）' if state_active else '没找到活动会话'}")

    ok_mic = rms > 0.0005
    ok_out = 0.75 < ratio < 1.6
    if ok_mic and ok_out:
        print("[自检] √ 链路通：系统默认麦克风 → RVC → 系统默认播放设备。\n"
              "        注意：请戴耳机；外放会被麦克风拾回去形成啸叫。\n"
              "        若听不到，检查默认设备是不是 S/PDIF 光口且没插光纤。")
        return 0
    if not ok_out:
        print("[自检] × 输出端点没按实时速率消费样本。可能原因："
              "① 该设备被别的程序独占 ② 采样率不支持 ③ 设备掉线")
    if not ok_mic:
        print("[自检] × 麦克风没信号。对着麦克风说话再跑一次；"
              "或用 --list-devices 换一个输入设备。")
    return 1


def selftest_loopback(args, oi, od):
    """通路自检：播 1kHz 试音到输出端，从 chat-mic 录回，确认 1kHz 在。
    这条通了，聊天软件选 chat-mic 就能听到变声后的声音。

    坑：必须与实际运行用同一个 host API。Voicemeeter 设备在列表里
    有 MME / DirectSound / WASAPI 三条同名条目，**只有 MME 那条在本机是通的**，
    混用会导致自检通过但实际没声音。
    """
    import sounddevice as sd
    devs = sd.query_devices()

    def find(sub, kind):
        for i, d in enumerate(devs):
            if sub.lower() not in d["name"].lower():
                continue
            if args.api is not None and args.api >= 0 and d["hostapi"] != args.api:
                continue
            if kind == "in" and d["max_input_channels"] < 1:
                continue
            if kind == "out" and d["max_output_channels"] < 1:
                continue
            return i, d
        return None, None

    oi, od = find(args.output, "out")
    ci, cd = find(args.chat_mic, "in")
    if oi is None or ci is None:
        print(f"[自检] api={args.api} 下设备不存在，退出")
        return 2

    osr, och = int(od["default_samplerate"]), int(od["max_output_channels"])
    csr, cch = int(cd["default_samplerate"]), int(cd["max_input_channels"])
    print(f"[自检] 输出: [{oi}] {od['name']} ch={och} sr={osr}")
    print(f"[自检] 录回: [{ci}] {cd['name']} ch={cch} sr={csr}")

    cap = int(csr * 2)
    buf = np.zeros((cap, cch), dtype=np.float32)
    pos = [0]

    def cb(indata, frames, t, st):
        n = min(frames, cap - pos[0])
        if n > 0:
            buf[pos[0]:pos[0] + n] = indata[:n]
            pos[0] += n

    rec = sd.InputStream(device=ci, channels=cch, samplerate=csr,
                         dtype="float32", callback=cb, blocksize=1024)
    with rec:
        rec.start()
        time.sleep(0.2)
        n = int(osr * 0.8)
        t = np.arange(n) / osr
        tone = (0.2 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
        data = np.stack([tone] * och, axis=1) if och >= 2 else tone[:, None]
        out = sd.OutputStream(device=oi, channels=och, samplerate=osr,
                              dtype="float32", blocksize=1024)
        with out:
            out.start()
            out.write(data)
        time.sleep(0.4)

    b = buf[:pos[0]]
    if len(b) < 1024:
        print("[自检] 录回数据不足 → 通路不通")
        return 1
    m = b.mean(axis=1)
    rms = float(np.sqrt(np.mean(m ** 2)))
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    freqs = np.fft.rfftfreq(len(m), 1.0 / csr)
    peak = float(freqs[int(np.argmax(spec))])
    band = (freqs > 940) & (freqs < 1060)
    band_e = float(np.sqrt(np.mean(spec[band] ** 2))) if band.any() else 0.0
    print(f"[自检] rms={rms:.5f} 峰值={peak:.1f}Hz 1k带能量={band_e:.2f}")
    if rms > 0.005 and abs(peak - 1000) < 200:
        print("[自检] √ 通路正常：聊天软件把麦克风选成"
              f"「{cd['name']}」即可收到变声后的声音")
        return 0
    print("[自检] × 没检测到 1kHz。检查："
          "① Voicemeeter 是否在运行 ② Voicemeeter GUI 里该输入是否路由到 B1")
    return 1


def run_file_mode(args, engine, out_idx, out_dev, play_sr):
    """文件输入模式：把 wav 过变声器后送到输出设备（端到端验证用）。

    不按实时速度，而是尽快跑完并把全部结果一次性送到输出设备，
    这样录回端拿到的就是完整的变声结果。
    """
    import soundfile as sf

    y, sr = sf.read(args.input_wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    print(f"[文件模式] 输入 {args.input_wav}  {len(y)/sr:.2f}s @ {sr}Hz")

    # 重采样到引擎输入采样率
    if sr != engine.in_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(engine.in_sr), int(sr))
        y = resample_poly(y, int(engine.in_sr // g), int(sr // g)).astype(np.float32)

    eng_block = int(engine.in_sr * args.block_ms / 1000)
    chunks = []
    t0 = time.time()
    for i in range(0, len(y) - eng_block + 1, eng_block):
        out = engine.process(y[i:i + eng_block])
        if out.size:
            chunks.append(out)
    proc_wall = time.time() - t0
    print(f"[文件模式] 变声完成：{len(chunks)} 块，耗时 {proc_wall:.2f}s")

    if not chunks:
        print("[文件模式] 没有输出")
        return 1
    sig = np.concatenate(chunks)
    # 输出采样率 → 设备采样率
    if engine.out_sr != play_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(play_sr), int(engine.out_sr))
        sig = resample_poly(sig, int(play_sr // g), int(engine.out_sr // g)).astype(np.float32)

    och = pick_out_channels(out_dev, args.out_channels)
    data = np.stack([sig] * och, axis=1) if och >= 2 else sig[:, None]
    out = sd_out(out_idx, och, play_sr)
    with out:
        out.start()
        out.write(data)
        out.write(np.zeros((int(play_sr * 2), och), dtype=np.float32))
    print(f"[文件模式] 已送出 {len(sig)/play_sr:.2f}s @ {play_sr}Hz → [{out_idx}] {out_dev['name']}")
    return 0


def sd_out(idx, ch, sr):
    import sounddevice as sd
    return sd.OutputStream(device=idx, channels=ch, samplerate=sr,
                           dtype="float32", blocksize=1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["rvc", "llvc"], default="rvc")
    ap.add_argument("--input", default="", help="输入设备名子串（麦克风）；"
                                                "写 default = 系统默认麦克风")
    ap.add_argument("--output", default="Voicemeeter Input",
                    help="输出设备名子串；写 default = 系统默认播放设备。"
                         "（本机实测通路：Voicemeeter Input → Out B1）")
    ap.add_argument("--out-channels", type=int, default=0,
                    help="输出声道数，0=自动（虚拟声卡用原生 8 声道，真实设备用 2 声道）")
    ap.add_argument("--chat-mic", default="Voicemeeter Out B1",
                    help="聊天软件里该选的麦克风设备（实测通路终点）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--api", type=int, default=-1,
                    help="host API：0=MME 1=DirectSound 2=WASAPI 3=WDM-KS；"
                         "-1=跟随设备自己（默认）。Voicemeeter 必须显式写 --api 0")
    ap.add_argument("--out-rate", type=int, default=0,
                    help="输出采样率，0=用设备默认。Windows 默认端点混音率是 96000，"
                         "走 WASAPI 时用 96000 可省掉 44.1k→96k 的重采样")
    ap.add_argument("--passthrough", action="store_true",
                    help="直通模式：不加载模型，麦克风直接送到输出。"
                         "用来分辨「延迟是变声器造成的还是输出链路造成的」")
    ap.add_argument("--input-api", type=int, default=None,
                    help="输入端单独指定 host API（麦克风与虚拟声卡可能不在同一个 API）")
    ap.add_argument("--block-ms", type=int, default=200)
    ap.add_argument("--model", default=None,
                    help="音色模型名（--list-models 看可用清单）；不给就用 "
                         "voice_changer.conf 里的设置")
    ap.add_argument("--pitch", type=int, default=None,
                    help="变调半音，-12~+12。男声→女声一般 +12；"
                         "0 = 不变调（只换音色，音高仍是原来的）")
    ap.add_argument("--list-models", action="store_true",
                    help="列出可用音色模型")
    ap.add_argument("--ctx", type=float, default=0.3, help="RVC 上下文秒数")
    ap.add_argument("--index-rate", type=float, default=0.75)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="跑通路自检：虚拟声卡=1kHz 录回验证；"
                         "真实/默认设备=麦克风电平 + 端点会话峰值验证")
    ap.add_argument("--record", default="", help="同时把输出录到该 wav（调试用）")
    ap.add_argument("--record-in", default="", help="把麦克风输入录到该 wav（调试用）")
    ap.add_argument("--input-wav", default="",
                    help="不用麦克风，改用这个 wav 当输入（端到端验证用）")
    ap.add_argument("--duration", type=float, default=0,
                    help="运行多少秒后自动停止（0 = 一直跑）")
    ap.add_argument("--blocking", action="store_true", default=True,
                    help="输出端用阻塞写（默认开；设备时钟定速，无空洞）")
    ap.add_argument("--callback-out", action="store_true",
                    help="输出端改用回调模式（会有空洞，仅用于对比）")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="输出增益倍数。VoiceMeeter 那段实测衰减约 10 倍，"
                         "默认 1.0；如聊天软件里音量偏小可调大")
    args = ap.parse_args()
    conf = load_conf()
    if args.model is None:
        args.model = conf.get("model", "dafeiyu")
    if args.pitch is None:
        args.pitch = int(conf.get("pitch", 0))
    print(f"音色: {args.model}   变调: {args.pitch:+d} 半音"
          + ("（来自 voice_changer.conf）" if args.model == conf.get("model") else ""))

    if args.list_devices:
        list_devices()
        return

    if args.list_models:
        list_models()
        return

    if args.selftest:
        sys.exit(selftest(args))

    import sounddevice as sd

    print("=== 实时变声器启动中 ===")

    in_idx, in_cands, in_dev = resolve_device(
        args.input, "in",
        args.input_api if args.input_api is not None else args.api)
    out_idx, out_cands, out_dev = resolve_device(args.output, "out", args.api)
    # 备选设备必须与主候选同采样率 —— 重采样器(to_out)是按 play_sr 建的，
    # 采样率不同的备选直接打不开（之前 96k 主设备 + 44.1k 备选就会失败）
    out_cands = [(i, d) for i, d in out_cands
                 if int(d["default_samplerate"]) == int(out_dev["default_samplerate"])]
    try:
        sys.path.insert(0, HERE)
        from session_peak import default_render_endpoint_name
        win_out = default_render_endpoint_name()
    except Exception:
        win_out = ""
    print(f"Windows 默认播放端点: {win_out or '(读不到)'}")
    print(f"PortAudio 默认设备号: 输入 {sd.default.device[0]} / 输出 {sd.default.device[1]}")
    print(f"输入: [{in_idx}] {in_dev['name']}  (api={in_dev['hostapi']}, "
          f"sr={in_dev['default_samplerate']:.0f})")
    print(f"输出: [{out_idx}] {out_dev['name']}  (api={out_dev['hostapi']}, "
          f"sr={out_dev['default_samplerate']:.0f}, "
          f"ch={pick_out_channels(out_dev, args.out_channels)})")

    cap_sr = int(in_dev["default_samplerate"])
    play_sr = args.out_rate if args.out_rate > 0 else int(out_dev["default_samplerate"])
    block = int(cap_sr * args.block_ms / 1000)

    if args.passthrough:
        engine = PassthroughEngine(cap_sr)
        print("模式: 直通（不加载模型）——用于分辨延迟是变声器还是输出链路造成的")
    else:
        engine = RvcEngine(args) if args.engine == "rvc" else LlvcEngine(args)
    print(f"引擎: {engine.name}")
    print(f"引擎采样率: in={engine.in_sr} out={engine.out_sr}  输出采样率={play_sr}")

    to_eng = make_resampler(cap_sr, engine.in_sr)
    to_out = make_resampler(engine.out_sr, play_sr)

    q = queue.Queue(maxsize=8)
    stats = {"blocks": 0, "late": 0, "proc_ms": [], "underrun": 0, "limited": 0}
    rec_chunks = []
    in_rec = []
    stop = threading.Event()

    def in_callback(indata, frames, time_info, status):
        if status:
            print(f"[输入] {status}", flush=True)
        if args.record_in:
            in_rec.append(indata[:, 0].copy())
        try:
            q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            stats["late"] += 1

    def engine_worker():
        while not stop.is_set():
            try:
                x = q.get(timeout=0.1)
            except queue.Empty:
                continue
            t0 = time.time()
            y16 = to_eng(x)
            if y16.size:
                y = engine.process(y16)
                if y.size:
                    out = to_out(y)
                    if out.size:
                        with out_lock:
                            out_ring.write(out.astype(np.float32))
            stats["blocks"] += 1
            stats["proc_ms"].append((time.time() - t0) * 1000)

    # ---- 输出缓冲：跨块连续累积（环形缓冲）----
    # 坑（曾导致输出断续、ASR 完全失败）：
    # 引擎每 200ms 才产出一块 8820 样本，而 sounddevice 的输出回调每
    # 1024 帧就要一次（44.1kHz 下约 23ms）。若用「队列 + get_nowait」，
    # 块与块之间输出回调必然取空 → 填零 → 信号被切成断续碎片
    # （实测 16.4% 纯零，ASR CER 96.6%）。
    # 正确做法：引擎把结果**连续写入**环形缓冲，回调按需顺序取，跨块拼接不丢样本。
    out_ring = _RingBuffer(capacity=play_sr * 4)
    out_lock = threading.Lock()
    # 输出块长（输出侧采样率），与引擎产出对齐
    block_out = int(play_sr * args.block_ms / 1000)

    def out_callback(outdata, frames, time_info, status):
        nch = outdata.shape[1]
        buf = np.zeros(frames, dtype=np.float32)
        with out_lock:
            got = out_ring.read(buf)
        if got < frames:
            stats["underrun"] += 1
        # 同一个信号灌到所有声道（VB-Audio 8 声道设备）
        outdata[:] = buf[:, None]
        if args.record and len(rec_chunks) < 4000:
            rec_chunks.append(buf.copy())

    def blocking_writer(stream, out_ch):
        """阻塞写线程：**块级写入**，由设备时钟定速，天然无空洞。

        为什么必须块级写而不是逐 1024 帧写：
        引擎每 200ms 产出一块 8820 样本；若按 1024 帧逐次 write，
        每次 write 都要等设备消费完 1024 帧（23ms），而引擎产出是突发的
        → 相位错位 → 累计欠载（实测 149 次，输出断续，ASR 完全失败）。
        改成「攒够一块就整块 write」后，一次 write 8820 样本 = 200ms，
        设备按自己的时钟匀速播放这段，写入与消费天然对齐。

        攒不满一块时先攒，不急着写（宁可延迟启动也不产生空洞）。
        """
        while not stop.is_set():
            with out_lock:
                avail = out_ring.size
            if avail < block_out:
                time.sleep(0.005)
                continue
            buf = np.zeros(block_out, dtype=np.float32)
            with out_lock:
                got = out_ring.read(buf)
            data = np.stack([buf] * out_ch, axis=1) if out_ch >= 2 else buf[:, None]
            if args.gain != 1.0:
                data = data * args.gain
                # 软限幅：避免大音量时削波失真
                # （引擎实测峰值 0.86，×3 会超过 1.0）
                peak = float(np.abs(data).max()) if data.size else 0.0
                if peak > 0.95:
                    data = np.tanh(data / 0.95) * 0.95
                    stats["limited"] += 1
            try:
                stream.write(data)
            except Exception as e:
                print(f"[输出] 阻塞写失败: {e}", flush=True)
                break
            if args.record and len(rec_chunks) < 4000:
                rec_chunks.append(buf.copy())

    print(f"\n采集块大小 = {args.block_ms} ms ({block} samples @ {cap_sr}Hz)")
    print("按 Ctrl+C 停止\n")

    if args.input_wav:
        # ---- 文件输入模式：用于端到端验证（不用麦克风）----
        return run_file_mode(args, engine, out_idx, out_dev, play_sr)

    inp = sd.InputStream(device=in_idx, channels=1, samplerate=cap_sr,
                         blocksize=block, callback=in_callback, dtype="float32")
    # 输出端用设备原生声道数（VB-Audio 是 8 声道），单声道可能送不到 Out B1。
    # 同名条目有多个（短名/长名），逐个尝试打开，第一个能用的为准。
    out_ch = int(out_dev["max_output_channels"])
    outp = None
    last_err = None
    use_blocking = args.blocking and not args.callback_out
    for idx_try, dev_try in out_cands:
        ch_try = pick_out_channels(dev_try, args.out_channels)
        for attempt in range(3):
            try:
                kw = dict(device=idx_try,
                          channels=ch_try,
                          samplerate=play_sr, blocksize=1024, dtype="float32")
                if use_blocking:
                    outp = sd.OutputStream(**kw)
                else:
                    outp = sd.OutputStream(callback=out_callback, **kw)
                out_ch = ch_try
                if idx_try != out_idx:
                    print(f"[输出] 改用设备条目 [{idx_try}] {dev_try['name']}")
                break
            except Exception as e:
                last_err = e
                time.sleep(0.8)
        if outp is not None:
            break
    if outp is None:
        print(f"[错误] 所有候选输出设备都打不开: {last_err}")
        sys.exit(1)
    print(f"输出声道 = {out_ch}  模式 = {'阻塞写(设备时钟定速)' if use_blocking else '回调'}")
    inp.start()
    outp.start()
    t = threading.Thread(target=engine_worker, daemon=True)
    t.start()
    if use_blocking:
        tw = threading.Thread(target=blocking_writer, args=(outp, out_ch), daemon=True)
        tw.start()

    try:
        last = 0
        t_run = time.time()
        while not stop.is_set():
            time.sleep(1.0)
            if args.duration and (time.time() - t_run) >= args.duration:
                print(f"\n[自动停止] 已运行 {args.duration}s")
                break
            if stats["blocks"] != last:
                last = stats["blocks"]
                p = stats["proc_ms"][-20:]
                avg = float(np.mean(p)) if p else 0
                print(f"[{time.strftime('%H:%M:%S')}] 已处理 {last} 块 | "
                      f"近20块均耗时 {avg:.1f} ms | 积压 {q.qsize()} | 丢弃 {stats['late']}")
    except KeyboardInterrupt:
        print("\n停止中...")
    finally:
        stop.set()
        inp.stop(); outp.stop()
        time.sleep(0.3)
        if args.record and rec_chunks:
            import soundfile as sf
            rec = np.concatenate(rec_chunks)
            sf.write(args.record, rec, play_sr)
            print(f"已录制: {args.record} ({len(rec)/play_sr:.1f}s, "
                  f"rms={float(np.sqrt(np.mean(rec**2))):.6f})")
        if args.record_in and in_rec:
            import soundfile as sf
            rec = np.concatenate(in_rec)
            sf.write(args.record_in, rec, cap_sr)
            rms = float(np.sqrt(np.mean(rec ** 2)))
            print(f"已录制输入: {args.record_in} ({len(rec)/cap_sr:.1f}s, rms={rms:.6f})")
        if stats["proc_ms"]:
            arr = np.array(stats["proc_ms"])
            print(f"\n统计: {len(arr)} 块 | 平均 {arr.mean():.1f} ms | "
                  f"最大 {arr.max():.1f} ms | 丢弃 {stats['late']} 块 | "
                  f"输出欠载 {stats['underrun']} 次 | 限幅 {stats['limited']} 次")


if __name__ == "__main__":
    main()
