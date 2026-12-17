# -*- coding: utf-8 -*-
"""实时变声会话：系统麦克风 → RVC → 指定输出设备。

与命令行版 `voice_changer_rt.py` 的实时链路同构，抽出来给 Web 服务用。

输出端用**块级阻塞写**：引擎每 200ms 产出一块，而声卡回调每 23ms 就要一次数据；
若按帧回调取，块与块之间必然取空 → 填零 → 信号被切成断续碎片
（实测 16.4% 纯零、ASR 完全失败）。整块 write 由设备时钟定速，天然无空洞。
"""
import math
import os
import queue
import threading
import time
from collections import deque

import numpy as np

from core.audio import RingBuffer, make_resampler, StreamingResampler
from core.cpu_affinity import pin_current_thread_to_p_cores, repin_current_thread
from core.devices import pick_out_channels, resolve_device
from core.denoise import is_enabled
from core.gate import NoiseGate


class RealtimeSession:
    def __init__(self, pool):
        self.pool = pool
        self.lock = threading.RLock()
        self.thread = None
        self.stop_flag = threading.Event()
        # 2026-12-17：本会话的 engine_worker / blocking_writer 线程（stop 时一起 join）
        self._workers = []
        self.state = "stopped"        # stopped | running | error
        self.error = ""
        self.cfg = {}
        self.stats = {"blocks": 0, "late": 0, "proc_ms": [], "underrun": 0,
                      "limited": 0, "den_ms": [], "started_at": 0}
        self._den_info = {}
        self.dev_info = {}
        self._q = None
        self._ring = None
        self._out_ch = 2
        self._play_sr = 44100
        self._cap_sr = 44100
        self._out2_sr = 0
        # 噪声门限（就是「灵敏度」）：输入块电平低于门限就不送进模型，
        # 直接输出静音 —— 免得环境噪音被 RVC 当成语音，变出一堆怪声音。
        # -99 = 关闭（默认行为和以前完全一样）。
        self.gate_db = -99.0
        self._in_db = deque(maxlen=10)      # 最近 10 块的输入电平（dBFS）
        self._gate_blocks = 0               # 被门限挡掉的块数
        # 门限的判定 + 输出整形（软边 + 迟滞）。档位仍是用户定的 gate_db。
        self._gate = NoiseGate(-99.0)
        # 门限挡掉的块：引擎内部状态要不要跟着推进？
        #   推进（喂静音块给引擎）→ 时间轴连续，但每块都吃一次 GPU 推理
        #   不推进 → 省 GPU，但引擎的左上下文缺一段（未验证的假设，见 core/gate.py）
        # 2026-12-16 实测：两种做法在「咔哒次数」上没差别（都是 0 次/秒），
        # 所以先选**不推进**（省一半 GPU，门限本来就是图省事用的）。
        self.gate_advance_engine = False
        self._gate_soft = True

    # ------------------------------------------------------------------
    def start(self, cfg):
        """cfg: {model, pitch, input, output, api, block_ms, ctx,
                 index_rate, gain, out_channels, out_rate}"""
        with self.lock:
            # 2026-12-17：只要还有旧线程（包括上次 stop 没来得及退完的），先收干净再起。
            # 之前只看 state=="running"：旧线程还活着时 start() 会换掉 stop_flag，
            # 旧线程看到的永远是「没停」→ 旧会话线程永不退出（zombie；实测抓到旧
            # engine_worker 挂了一个多小时）。若旧流没关，旧会话还会继续跑降噪/RVC。
            if self.state == "running" or (self.thread is not None and self.thread.is_alive()):
                self.stop()
            self.cfg = dict(cfg)
            self.set_gate(cfg.get("noise_gate_dbfs", -99.0))
            self.gate_advance_engine = bool(int(cfg.get("gate_advance_engine", 0) or 0))
            self._gate_soft = bool(int(cfg.get("gate_soft", 1) or 0))
            self.stop_flag = threading.Event()
            self.error = ""
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            # 等它起来或失败（最多 90 秒：加载大索引要时间）
            for _ in range(900):
                if self.state in ("running", "error"):
                    break
                time.sleep(0.1)
            if self.state == "error":
                raise RuntimeError(self.error)
            return self.status()

    def stop(self):
        with self.lock:
            self.stop_flag.set()
            t = self.thread
            self.thread = None
            workers = list(self._workers)
            self._workers = []
        if t and t.is_alive():
            t.join(timeout=3)
        # 2026-12-17：嵌套线程（engine_worker / blocking_writer）以前不 join →
        # stop 后还赖在进程里（实测挂了一个多小时的新旧两套线程）。现在一并收掉。
        for w in workers:
            if w.is_alive():
                w.join(timeout=1.0)
        self.state = "stopped"
        return self.status()

    def set_gate(self, dbfs) -> float:
        """设噪声门限（dBFS）。-99 = 关闭。**热生效**，不用重启会话。

        门限判的是**输入块**的电平（RMS → dBFS）：
        低于门限 → 这一块不送进 RVC，直接输出等长静音。
        静音块的长度和正常路径完全一致（走同一个重采样器），
        否则 ring 里的数据会越积越多/越吃越少，输出节奏会漂。

        2026-12-16：判定与输出整形拆开了 ——
        档位还是这个 dbfs（由用户调），但**怎么用**这个档位改了：
          · 迟滞：判定为「在说话」后，要低到 dbfs-3dB 才重新判静音（词不再被切碎）
          · 软边：进出静音各淡 10 ms（硬跳变 → 渐变，消除每 200ms 一次的咔哒）
        """
        try:
            v = float(dbfs)
        except (TypeError, ValueError):
            v = -99.0
        v = max(-99.0, min(0.0, v))
        with self.lock:
            self.gate_db = v
            self._gate.dbfs = v
        return v

    def status(self):
        with self.lock:
            s = dict(self.stats)
            proc = s.pop("proc_ms", [])
            s["avg_proc_ms"] = float(np.mean(proc[-20:])) if proc else 0.0
            s["max_proc_ms"] = float(np.max(proc)) if proc else 0.0
            s["running"] = self.state == "running"
            s["state"] = self.state
            s["error"] = self.error
            s["cfg"] = dict(self.cfg)
            s["noise_gate_dbfs"] = self.gate_db
            s["in_db"] = float(np.mean(self._in_db)) if self._in_db else 0.0
            s["gated"] = self._gate_blocks
            # 2026-12-17：前端降噪（off / gtcrn / dpdfnet）的生效状态与耗时
            den_t = s.pop("den_ms", [])
            s["denoise"] = dict(self._den_info)
            s["avg_den_ms"] = float(np.mean(den_t[-20:])) if den_t else 0.0
            s["max_den_ms"] = float(np.max(den_t)) if den_t else 0.0
            s["devices"] = dict(self.dev_info)
            s["model_loaded"] = self.pool.current
            # 2026-12-16：**实际生效**的引擎参数（不是启动时的 cfg 快照）。
            # cfg.index_rate 反映的是「会话启动时传进去的值」，
            # 页面滑块热改后它是旧数 → 看起来像「改了没生效」，
            # 其实是两个不同的量。这里报引擎上真正的值。
            try:
                _eng = self.pool.engine
                if _eng is not None:
                    s["engine_index_rate"] = float(getattr(_eng.rt, "index_rate", 0.0))
                    s["engine_pitch"] = int(getattr(_eng, "pitch", 0))
                    s["engine_model"] = str(getattr(_eng, "model_name", ""))
                    s["engine_x_pad"] = float(getattr(_eng.rt, "x_pad", 0.0))
                    # pipeline 上真正生效的补零长度（整数秒）
                    try:
                        s["engine_t_pad"] = int(getattr(_eng.rt.vc.vc, "t_pad", 0))
                    except Exception:
                        pass
            except Exception:
                pass
            s["uptime"] = (time.time() - self.stats["started_at"]) if s["started_at"] else 0
            s["threads"] = self._thread_info()
            s["cpu"] = self._cpu_info()
            return s

    @staticmethod
    def _thread_info():
        """当前生效的 CPU 线程上限（2026-12-16 新增，给排障/页面用）。"""
        info = {"omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
                "cpu_count": os.cpu_count()}
        try:
            import torch
            info["torch_threads"] = torch.get_num_threads()
        except Exception:
            pass
        try:
            import faiss
            info["faiss_threads"] = faiss.omp_get_max_threads()
        except Exception:
            pass
        return info

    _cpu_info_cache = {"t": 0.0, "v": {}}

    @staticmethod
    def _cpu_info():
        """本进程 CPU 占用（%）：>100% 表示多核在干活，空转时会飙到几百 %。

        2026-12-17：结果缓存 1 秒 —— 这里 psutil.num_threads (~5 ms) +
        torch.cuda.is_available (~4 ms) 每次 status() 都跑；页面每秒轮询
        + 多个标签页时实测能把一个 HTTP 工作线程吃到 0.4~0.5 核。
        """
        now = time.time()
        c = RealtimeSession._cpu_info_cache
        if c["v"] and now - c["t"] < 1.0:
            return dict(c["v"])
        info = {}
        try:
            import psutil
            p = psutil.Process()
            info["cpu_percent"] = p.cpu_percent(interval=None)
            info["num_threads"] = p.num_threads()
            info["rss_mb"] = round(p.memory_info().rss / 1048576, 1)
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                info["gpu_mem_mb"] = round(
                    torch.cuda.memory_allocated() / 1048576, 1)
                info["gpu_util_percent"] = int(
                    torch.cuda.utilization())
        except Exception:
            pass
        c["t"] = now
        c["v"] = dict(info)
        return info

    # ------------------------------------------------------------------
    def _run(self):
        import sounddevice as sd
        from core import models as models_mod

        cfg = self.cfg
        # 2026-12-17：**本地捕获**本轮会话的停止信号。start() 会新建 Event 替换
        # self.stop_flag，而旧的 _run / engine_worker / blocking_writer 线程如果
        # 动态读 self.stop_flag，就会看到新 Event（未置位）→ 永不退出（zombie）。
        stop_ev = self.stop_flag
        inp = None
        outp = None
        out2 = None
        to_out2 = None
        out2_ch = 2
        try:
            api = int(cfg.get("api", -1))
            in_spec = cfg.get("input") or "default"
            out_spec = cfg.get("output") or "default"
            block_ms = int(cfg.get("block_ms", 200))
            gain = float(cfg.get("gain", 1.0))
            pitch = int(cfg.get("pitch", 0))
            ctx = float(cfg.get("ctx", 0.3))
            index_rate = float(cfg.get("index_rate", 0.75))
            out_ch_override = int(cfg.get("out_channels", 0))
            out_rate_override = int(cfg.get("out_rate", 0))
            # 第二路输出（tee）：变声声音**额外**写到一个物理播放设备（耳机/音箱）。
            out2_spec = (cfg.get("output2") or "").strip()
            out2_api = int(cfg.get("output2_api", -1))

            in_api = int(cfg.get("input_api", -1))
            in_idx, in_cands, in_dev = resolve_device(in_spec, "in", in_api)
            out_api = int(cfg.get("output_api", api))
            out_idx, out_cands, out_dev = resolve_device(out_spec, "out", out_api)
            # 备选设备必须同采样率 —— 重采样器按主设备采样率建
            out_cands = [(i, d) for i, d in out_cands
                         if int(d["default_samplerate"]) == int(out_dev["default_samplerate"])]
            self._cap_sr = int(in_dev["default_samplerate"])
            self._play_sr = out_rate_override or int(out_dev["default_samplerate"])

            reloaded, load_ms = self.pool.ensure(cfg.get("model", "dafeiyu"), pitch=pitch,
                                                 ctx_sec=ctx, index_rate=index_rate,
                                                 x_pad=float(cfg.get("x_pad", 0.1)),
                                                 ola=bool(cfg.get("ola", True)),
                                                 ola_ctx_sec=float(cfg.get("ola_ctx", 0.08)),
                                                 torch_threads=int(cfg.get("torch_threads", 0) or 0),
                                                 faiss_threads=int(cfg.get("faiss_threads", 0) or 0))
            engine = self.pool.engine

            self.dev_info = {
                "input": {"index": in_idx, "name": in_dev["name"],
                          "api": int(in_dev["hostapi"]), "sr": self._cap_sr},
                "output": {"index": out_idx, "name": out_dev["name"],
                           "api": int(out_dev["hostapi"]), "sr": self._play_sr},
                "model": engine.model_name, "engine_sr": engine.out_sr,
                "reloaded": reloaded, "load_ms": round(load_ms, 1),
            }

            # 2026-12-16 01:35 回退：跨块连续重采样（StreamingResampler）
            #   在离线模拟里包络周期性 1.110 → 1.089，但**真实链路上更严重**
            #   （真人试听反馈：反而严重了很多）→ 改回无状态 make_resampler。
            #   StreamingResampler 类仍在 core/audio.py 里，只是不再被实时链路调用。
            # resample_poly 无状态 → 每块从零状态启动 FIR → 每个块边界留一个不连续
            # （实测 44.1k→16k 那级：边界跳变 p90 0.0194，跨块连续 0.0096，
            #   理想整段 0.0092）。第①级最致命：断口进到了**模型的输入**，
            #   模型会把它复现到输出 → 「每 200 ms 一次的固定节奏起伏」。
            # 长度与记账完全不变（每块仍输出 ceil(N*up/down) 样本）。
            # ---- 前端降噪（可选）：cfg["denoise"] = off / gtcrn / dpdfnet ---- #
            # 2026-12-17：插在 RVC 之前。DPDFNet(48k) 输出 48k 再进 to_eng→16k；
            # GTCRN(16k) 输出 16k 直接就是 RVC 的输入采样率。
            # 输出长度与不降噪时一致（每块仍 3200 样本 @16k）→ 记账/静音块/OLA 不变。
            den = None
            den_info = {}
            den_kind = str(cfg.get("denoise", "off") or "off").strip().lower()
            if is_enabled(den_kind):
                try:
                    from core.denoise import SpeechDenoiser
                    _t_d0 = time.time()
                    den = SpeechDenoiser(den_kind, num_threads=1)
                    den_info = dict(den.info())
                    den_info.update({"active": True,
                                     "load_ms": round((time.time() - _t_d0) * 1000.0, 1)})
                    print("[实时会话] 降噪已启用: %s sr=%d hop=%d 算法延迟≈%.0f ms 加载 %.0f ms"
                          % (den.kind, den.sr, den.hop, den.latency_ms,
                             den_info["load_ms"]), flush=True)
                except Exception as e:  # noqa: BLE001
                    print("[实时会话] 降噪起不来，改为不降噪: %s: %s"
                          % (type(e).__name__, e), flush=True)
                    den = None
                    den_info = {"name": den_kind, "active": False, "error": str(e)}
            self._den_info = den_info
            to_eng = make_resampler(den.sr if den is not None else self._cap_sr,
                                    engine.in_sr)
            to_out = make_resampler(engine.out_sr, self._play_sr)
            # 当前引擎引用（可被模型池热替换）
            eng_ref = [engine]
            eng_sr = [(engine.in_sr, engine.out_sr)]
            # ---- 块间交叉淡化（消「哒哒哒」）-------------------------------- #
            # RVC 是**按块推理**的：每块末尾会留一个与信号幅度成比例的断口
            # （实测边界跳变 = 块内的 18 倍，最大接近满量程 → 耳朵里每秒 5 声「哒」）。
            # 做法：每块**扣住**最后 M 个样本（M = 5 ms），下一块把这 M 个样本
            #       和自己的开头做线性淡化混合再输出。
            # 长度严格不变：每块仍然输出 len(y) 个样本（M + (len-M)），
            #                环形缓冲的记账不会漂。
            # 淡化在**播放率**这个域做（在 to_out 之后），
            # 这样一次淡化同时盖住「引擎接缝」和「重采样器接缝」
            xf_n = max(1, int(0.005 * float(self._play_sr)))
            xf_tail = None            # 上一块扣住的尾巴
            # 引擎内已经做了 OLA（重叠 + 等功率淡化）时，服务端这一层必须关掉：
            # 两次线性淡化叠在同一个接缝上 → 接缝处多出一个幅度凹陷。
            use_xf = not bool(cfg.get("ola", False))

            def xfade_block(y):
                """块间交叉淡化；返回长度与 y 完全相同。"""
                nonlocal xf_tail
                if not use_xf:
                    return y
                M = xf_n
                if y.size < M + 1:
                    return y
                if xf_tail is None:
                    # 第一块：前面补 M 个静音（启动瞬间本来也是静音，听不出来）
                    out = np.concatenate([np.zeros(M, dtype=np.float32),
                                          y[:-M]]).astype(np.float32)
                else:
                    f = np.linspace(0.0, 1.0, M, dtype=np.float32)
                    head = (xf_tail * (1.0 - f) + y[:M] * f).astype(np.float32)
                    out = np.concatenate([head, y[M:]]).astype(np.float32)
                xf_tail = y[-M:].copy()
                return out
            block = int(self._cap_sr * block_ms / 1000)
            block_out = int(self._play_sr * block_ms / 1000)

            q = queue.Queue(maxsize=8)
            ring = RingBuffer(capacity=self._play_sr * 4)
            self._q = q
            self._ring = ring
            stats = self.stats
            stats.update({"blocks": 0, "late": 0, "proc_ms": [], "underrun": 0,
                          "limited": 0, "den_ms": [], "started_at": time.time()})
            out_lock = threading.Lock()
            self._out_ch = pick_out_channels(out_dev, out_ch_override)

            def in_callback(indata, frames, time_info, status):
                if status:
                    print(f"[输入] {status}", flush=True)
                try:
                    q.put_nowait(indata[:, 0].copy())
                except queue.Full:
                    stats["late"] += 1

            def engine_worker():
                nonlocal to_eng, to_out, den
                # 2026-12-17：混合核 CPU 上，Windows 会把普通优先级的工作线程放到 E 核，
                # DPDFNet 在 E 核慢 2.4×（实测 58 ms → 150 ms / 200 ms 块）。
                # 把「降噪 + 引擎 + 重采样」这一条线的线程钉到性能核上。
                pin_current_thread_to_p_cores()
                gate = self._gate
                gate.prepare(self._play_sr)
                while not stop_ev.is_set():
                    try:
                        x = q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    t0 = time.time()
                    # 2026-12-17：每块确认工作线程还在性能核上（幂等、微秒级）
                    repin_current_thread()
                    # 2026-12-16：每块都从**模型池**取当前引擎。
                    # 之前是把启动时的引擎对象抓成局部变量（engine = self.pool.engine），
                    # 池里换了引擎（换音色/热重载）后，会话还在用旧对象 →
                    # 页面滑块改了「音色相似度(index_rate)」看着没反应。
                    # 现在跟随池里的引擎；采样率变了才重建重采样器。
                    eng = self.pool.engine
                    if eng is not None and eng is not eng_ref[0]:
                        eng_ref[0] = eng
                        if (eng.in_sr, eng.out_sr) != eng_sr[0]:
                            eng_sr[0] = (eng.in_sr, eng.out_sr)
                            to_eng = make_resampler(
                                den.sr if den is not None else self._cap_sr, eng.in_sr)
                            to_out = make_resampler(eng.out_sr, self._play_sr)
                    eng = eng_ref[0]
                    # 前端降噪（可选）：毛病时自动停用本会话的降噪，不拖垮整条链路
                    if den is not None:
                        _td = time.time()
                        try:
                            xsrc = den.process(x, self._cap_sr)
                        except Exception as e:  # noqa: BLE001
                            print("[实时会话] 降噪出错，本会话停用降噪: %s" % e, flush=True)
                            den = None
                            self._den_info = {"name": den_kind, "active": False,
                                              "error": str(e)}
                            to_eng = make_resampler(self._cap_sr, eng.in_sr)
                            xsrc = x
                        else:
                            stats["den_ms"].append((time.time() - _td) * 1000.0)
                            if len(stats["den_ms"]) > 600:
                                del stats["den_ms"][:300]
                    else:
                        xsrc = x
                    y16 = to_eng(xsrc)
                    if y16.size:
                        # 输入电平（dBFS）：门限判据 + 页面上显示"当前多响"
                        rms = float(np.sqrt(np.mean(np.square(y16.astype(np.float64)))))
                        db = 20.0 * math.log10(rms + 1e-9)
                        self._in_db.append(db)
                        # 2026-12-16：判定交给 core/gate.py（带迟滞），
                        # 输出整形（软边）也在那里做。
                        # 旧写法是「db < gate_db 就整块置零」→ 硬跳变，
                        # 每 200 ms 一次 = 耳朵里的「哒哒哒」。
                        opened = gate.decide(db)
                        if not opened:
                            # 低于门限 → 当成静音，不送模型
                            self._gate_blocks += 1
                            # 静音块走**同一个重采样器**，长度和正常路径一致（否则 ring 会漂）
                            # 静音块长度必须和「走引擎」时完全一样，否则时间轴会跳：
                            #   引擎输出长度 = 输入长度 × (引擎输出率 / 引擎输入率)
                            #   之前这里写 np.zeros_like(y16)（16k 的输入块当 40k 用），
                            #   出来只有 3528 样本（应为 8820）→ 每挡一块就少 120 ms
                            #   → 音频跳一下 → 耳朵里「哒哒哒」（2026-12-15 定位）
                            _ein = float(getattr(eng, "in_sr", 16000) or 16000)
                            _n_out = int(len(y16) * (float(eng.out_sr) / _ein))
                            if self.gate_advance_engine:
                                # 让引擎状态也推进（喂静音块）：时间轴连续，
                                # 代价是这一块也吃一次 GPU 推理。
                                y = eng.process(np.zeros(len(y16), dtype=np.float32))
                                out = to_out(y[:_n_out] if y.size else
                                             np.zeros(_n_out, dtype=np.float32))
                                out = gate.shape(out, False) if self._gate_soft else out
                            else:
                                out = to_out(np.zeros(_n_out, dtype=np.float32))
                                out = gate.shape(out, False) if self._gate_soft else out
                            out = xfade_block(out)

                            if out.size:
                                with out_lock:
                                    ring.write(out.astype(np.float32))
                        else:
                            y = eng.process(y16)
                            if y.size:
                                out = to_out(y)
                                out = gate.shape(out, True) if self._gate_soft else out
                                out = xfade_block(out)
                                if out.size:
                                    with out_lock:
                                        ring.write(out.astype(np.float32))
                    stats["blocks"] += 1
                    stats["proc_ms"].append((time.time() - t0) * 1000)
                    if len(stats["proc_ms"]) > 600:
                        del stats["proc_ms"][:300]

            def open_input():
                st = sd.InputStream(device=in_idx, channels=1, samplerate=self._cap_sr,
                                    blocksize=block, callback=in_callback, dtype="float32")
                st.start()
                return st

            def open_output():
                last = None
                for idx_try, dev_try in out_cands:
                    ch_try = pick_out_channels(dev_try, out_ch_override)
                    for _ in range(3):
                        st = None
                        try:
                            st = sd.OutputStream(device=idx_try, channels=ch_try,
                                                 samplerate=self._play_sr, blocksize=1024,
                                                 dtype="float32")
                            st.start()
                            self._out_ch = ch_try
                            return st
                        except Exception as e:
                            last = e
                            if st is not None:
                                try:
                                    st.close()
                                except Exception:
                                    pass
                            time.sleep(0.8)
                raise RuntimeError(f"输出设备打不开: {last}")

            # 起流带重试：WASAPI 后端在设备刚被别的流用过时，
            # start 会报 "WdmSyncIoctl ... GLE = 0x490"（ERROR_NOT_FOUND）。
            # 每次失败要**重建流对象**（关掉的流不能再 start）。
            def with_retry(factory, label):
                last = None
                for attempt in range(5):
                    st = None
                    try:
                        st = factory()
                        return st
                    except Exception as e:
                        last = e
                        print(f"[实时会话] {label} 启动失败({attempt+1}/5): {e}", flush=True)
                        if st is not None:
                            try:
                                st.close()
                            except Exception:
                                pass
                        time.sleep(1.0)
                raise RuntimeError(f"{label} 起不来: {last}")

            inp = with_retry(open_input, "输入流")
            outp = with_retry(open_output, "输出流")

            # ---- 第二路输出（tee）：变声声音额外写进一个物理播放设备 ----------
            # 为什么要：2026-12-15 实测，本机的 Voicemeeter **物理输出 A1/A2 是死的**
            # （同一个 1 kHz 测试音：B1 上 −20.5 dBFS，A1 上 −92.4 dBFS）
            # → 变声声音进得了 Voicemeeter，却送不到耳机/音箱。
            # 这一路让变声声音**绕过 Voicemeeter**，直接写进选定的播放设备。
            # 开不了就只关掉这一路，**绝不影响主链路**（给聊天软件的那路）。
            if out2_spec:
                try:
                    o2_idx, _o2_cands, o2_dev = resolve_device(out2_spec, "out", out2_api)
                    self._out2_sr = int(o2_dev["default_samplerate"])
                    to_out2 = make_resampler(self._play_sr, self._out2_sr)
                    out2_ch = pick_out_channels(o2_dev, 0)

                    def open_output2():
                        st = sd.OutputStream(device=o2_idx, channels=out2_ch,
                                             samplerate=self._out2_sr, blocksize=1024,
                                             dtype="float32")
                        st.start()
                        return st

                    out2 = with_retry(open_output2, "副输出流")
                    print(f"[实时会话] 第二路输出: {o2_dev['name']} "
                          f"（{self._out2_sr} Hz / {out2_ch} 声道）", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[实时会话] 第二路输出开不了（不影响主链路）: {e}", flush=True)
                    out2 = None
                    to_out2 = None

            def blocking_writer():
                nonlocal out2
                pin_current_thread_to_p_cores(log=False)
                while not stop_ev.is_set():
                    with out_lock:
                        avail = ring.size
                    if avail < block_out:
                        time.sleep(0.005)
                        continue
                    buf = np.zeros(block_out, dtype=np.float32)
                    with out_lock:
                        ring.read(buf)
                    sig = buf
                    if gain != 1.0:
                        sig = buf * gain
                        peak = float(np.abs(sig).max()) if sig.size else 0.0
                        if peak > 0.95:
                            sig = np.tanh(sig / 0.95) * 0.95
                            stats["limited"] += 1
                    data = (np.stack([sig] * self._out_ch, axis=1)
                            if self._out_ch >= 2 else sig[:, None])
                    try:
                        outp.write(data)
                    except Exception as e:
                        print(f"[输出] 阻塞写失败: {e}", flush=True)
                        break
                    # 第二路：同一份信号（同样的增益/限幅）直接写进物理播放设备
                    if out2 is not None and to_out2 is not None:
                        try:
                            b2 = to_out2(sig)
                            if b2.size:
                                d2 = (np.stack([b2] * out2_ch, axis=1)
                                      if out2_ch >= 2 else b2[:, None])
                                out2.write(d2)
                        except Exception as e:  # noqa: BLE001
                            print(f"[输出] 副输出写失败（关掉副输出，主链路不受影响）: {e}",
                                  flush=True)
                            try:
                                out2.close()
                            except Exception:
                                pass
                            out2 = None

            self.state = "running"
            tw = threading.Thread(target=engine_worker, daemon=True)
            tw.start()
            tw2 = threading.Thread(target=blocking_writer, daemon=True)
            tw2.start()
            self._workers = [tw, tw2]
            while not stop_ev.is_set():
                time.sleep(0.2)
        except Exception as e:
            import traceback
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"
            print(f"[实时会话] 失败: {self.error}", flush=True)
            traceback.print_exc()
        finally:
            # 关键：异常路径也必须把设备释放掉。
            # 否则麦克风/声卡被这个进程占住 → 之后的启动全部报
            # "Unanticipated host error / WdmSyncIoctl"（实测踩过）。
            for st in (inp, outp, out2):
                if st is None:
                    continue
                try:
                    st.stop()
                except Exception:
                    pass
                try:
                    st.close()
                except Exception:
                    pass


class FileConverter:
    """离线变声：音频文件 → 音频文件（给 Web UI 的「文件变声」用）。"""

    def __init__(self, pool):
        self.pool = pool

    def convert(self, path, out_path, model=None, pitch=0, ctx=0.3,
                index_rate=0.75, block_ms=200, ola=True, ola_ctx=0.08,
                x_pad=0.1):
        import soundfile as sf
        from core import models as models_mod

        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        self.pool.ensure(model or "dafeiyu", pitch=pitch, ctx_sec=ctx,
                         index_rate=index_rate, x_pad=x_pad,
                         ola=bool(ola), ola_ctx_sec=float(ola_ctx))
        engine = self.pool.engine
        to_eng = make_resampler(sr, engine.in_sr)
        bs = int(engine.in_sr * block_ms / 1000)
        chunks = []
        for i in range(0, max(len(y) - bs + 1, 1), bs):
            block = y[i:i + bs]
            if block.size < bs:
                break
            out = engine.process(to_eng(block))
            if out.size:
                chunks.append(out)
        sig = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if sig.size and engine.out_sr != sr:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), int(engine.out_sr))
            sig = resample_poly(sig, sr // g, engine.out_sr // g).astype(np.float32)
        sf.write(out_path, sig, sr)
        return {"duration": len(sig) / sr if sr else 0.0, "sample_rate": sr}
