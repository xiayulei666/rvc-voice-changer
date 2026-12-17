# -*- coding: utf-8 -*-
"""变声服务：HTTP API + Web UI。

- 端口：**14101**（默认；可用 --port 改）
- 只监听 127.0.0.1（本机调用）。要用局域网访问就传 --host 0.0.0.0。

启动：
    python server\\app.py --port 14101 --open
或双击 `启动变声服务.bat`
"""
import argparse
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 2026-12-16：CPU 占用控制。**必须最先 import**（它只做 os.environ 设置，
# 而 OMP_WAIT_POLICY / KMP_BLOCKTIME 必须在 numpy / torch 初始化 OpenMP 之前设，
# 之后再改是无效的）。实测：现状 CPU/墙钟 5.81×（≈9 个核常驻空转），
# 限线程后 1.48×，CPU 时间 −77%，墙钟还略快。详见 core/perf.py。
from core import perf as _perf  # noqa: E402

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from core import models as models_mod
from core.devices import default_output_endpoint_name, list_devices
from core.engines import EnginePool
from core.realtime import FileConverter, RealtimeSession

APP_DIR = os.path.join(ROOT, "server")
STATIC_DIR = os.path.join(APP_DIR, "static")
CONFIG_PATH = os.path.join(ROOT, "voice_changer.conf")
WORK_DIR = os.path.join(ROOT, "audio", "web")

DEFAULT_CONFIG = {
    "model": "TalkTalkAI",
    "pitch": 12,
    "input": "default",
    "output": "default",
    "api": 2,               # 2 = WASAPI（端点延迟 6.7ms；MME 是 192ms）
    "input_api": -1,        # 输入端跟随设备自己的接口
    "output_api": 2,        # 输出端默认走 WASAPI
    "block_ms": 150,
    "ctx": 0.1,
    # 模型填充长度 x_pad（RVC pipeline 的 np.pad(t_pad)）。值越大 → 模型边缘效应
    # 被推得离取窗更远 → 分块推理的边界伪音越轻。
    # 2026-12-16 夜实测（真实录音，200ms 块，包络周期性；整段渲染基准 1.015×）：
    #   x_pad=0.1  1.059×   ← 改动前
    #   x_pad=0.3  1.065×
    #   x_pad=0.5  1.050×
    #   x_pad=0.8  1.023×   ← 现在的值（接近基准）
    #   x_pad=1.2  1.033×   （过了头会反弹）
    # 代价：每块计算量上升（52 → 60 ms/块），端到端延迟 +8 ms。
    # 根因：RVC 每块推理时在输入两侧补 t_pad 个零 → 每块都在「内容/静音」
    # 边界上推理 → 边缘效应每 200ms 出现一次（耳朵里的「哒哒哒」）。
    "x_pad": 0.8,
    # OLA（overlap-add）：引擎内把「每块推理的硬拼接」化成「重叠区等功率交叉淡化」。
    # 2026-12-16 离线实测（同一段平稳发音，200 ms 栅格相位锁定集中度）：
    #   现状（取尾部）17.4×  边界台阶 0.109  台阶/块内瞬态 2.9×
    #   OLA            1.5×  边界台阶 0.025  比值 0.63×
    #   整段渲染基准   1.45×（最干净）
    # 代价：输出整体滞后 ola_ctx 秒（默认 80 ms），且服务端那层 5 ms 淡化会自动关掉
    #       （两次淡化叠在同一个接缝上会多出一个幅度凹陷）。
    # 关掉：把 ola 设为 0 / False → 回到改动前的行为。
    # 用 int 存（conf 是纯文本，True/False 字符串写回去会读不回来）
    "ola": 1,
    "ola_ctx": 0.08,
    "index_rate": 0.75,
    "gain": 1.0,
    "out_channels": 0,
    "out_rate": 0,
    # 噪声门限（dBFS）=「灵敏度」：输入块电平低于它就不送模型，直接输出静音。
    # -99 = 关闭（默认行为不变）。热生效，不用重启会话。
    "noise_gate_dbfs": -99.0,
    # 第二路输出（tee）：变声声音**额外**写到这个物理播放设备（耳机/音箱）。
    # 空 = 不开。改它要重启实时会话（副输出流是会话启动时开的）。
    "output2": "",
    "output2_api": -1,
    # CPU 线程上限（0 = 用 core/perf.py 的默认值 4）。
    # 2026-12-16 实测：不限线程时 CPU/墙钟 5.81×（≈9 个核常驻空转），
    # 限到 torch=4 / faiss=2 后 1.48×，CPU 时间 −77%，墙钟还略快。
    # 调大 = 单块更快但更吃 CPU；调小 = 更省 CPU 但单块更慢。
    "torch_threads": 4,
    "faiss_threads": 2,
    # 前端语音增强（降噪），进 RVC 之前：off / gtcrn / dpdfnet。
    # 2026-12-17 加：模型在 models\denoise\ 下（见 core/denoise.py）。
    # 改它要重启实时会话（降噪器是会话启动时创建的）。
    "denoise": "off",
}

app = FastAPI(title="变声", version="1.0.0",
              description="本地 RVC v2 实时变声服务：换模型 / 换音色 / 实时输出 / 文件变声")

pool = EnginePool(device="cuda")
session = RealtimeSession(pool)
converter = FileConverter(pool)


# ---------------- 配置 ----------------
def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k in cfg:
                        try:
                            cfg[k] = int(v) if isinstance(cfg[k], int) else (
                                float(v) if isinstance(cfg[k], float) else v)
                        except ValueError:
                            pass
        except Exception:
            pass
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write("# 变声服务设置（Web UI 保存时自动更新）\n")
        for k in DEFAULT_CONFIG:
            f.write(f"{k}={cfg.get(k)}\n")


CONFIG = load_config()


# ---------------- 基础信息 ----------------
@app.get("/api/health")
def health():
    return {
        "ok": True,
        "name": "变声",
        "version": app.version,
        "port": 14101,
        "model_loaded": pool.current,
        "realtime": session.status(),
        "default_endpoint": (default_output_endpoint_name()
                             or list_devices()["default_output_name"]),
    }


@app.get("/api/devices")
def devices():
    return list_devices()


@app.get("/api/models")
def models():
    return models_mod.discover()


@app.get("/api/config")
def get_config():
    return CONFIG


def _apply_thread_limits():
    """按配置重设 CPU 线程上限（热生效，不需要重启会话）。"""
    tt = int(CONFIG.get("torch_threads") or 0)
    ft = int(CONFIG.get("faiss_threads") or 0)
    info = {}
    try:
        import torch
        n = tt if tt > 0 else _perf.TORCH_THREADS
        torch.set_num_threads(n)
        info["torch_threads"] = torch.get_num_threads()
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = str(e)
    try:
        import faiss
        n = ft if ft > 0 else _perf.FAISS_THREADS
        faiss.omp_set_num_threads(n)
        info["faiss_threads"] = faiss.omp_get_max_threads()
    except Exception as e:  # noqa: BLE001
        info["faiss_error"] = str(e)
    return info


@app.post("/api/config")
def set_config(payload: dict):
    for k, v in (payload or {}).items():
        if k in DEFAULT_CONFIG:
            CONFIG[k] = v
    save_config(CONFIG)
    if "torch_threads" in (payload or {}) or "faiss_threads" in (payload or {}):
        return {"ok": True, "config": CONFIG, "threads": _apply_thread_limits()}
    return {"ok": True, "config": CONFIG}


@app.get("/api/threads")
def get_threads():
    """当前生效的线程限制（给页面/排障用）。"""
    info = _apply_thread_limits()
    info["omp_wait_policy"] = os.environ.get("OMP_WAIT_POLICY")
    info["cpu_count"] = os.cpu_count()
    return info


# ---------------- 音色 ----------------
@app.post("/api/voice")
def set_voice(payload: dict):
    """切换音色 / 变调 / 噪声门限（热切换，不重启服务）。"""
    payload = payload or {}
    name = payload.get("model")
    pitch = int(payload.get("pitch", CONFIG["pitch"]))
    index_rate = float(payload.get("index_rate", CONFIG["index_rate"]))
    gate = payload.get("noise_gate_dbfs")
    if gate is not None:
        CONFIG["noise_gate_dbfs"] = session.set_gate(gate)
    if not name:
        # 只改门限 / 只改索引率（音色不动）
        changed = False
        if gate is not None:
            changed = True
        if "index_rate" in payload:
            # 2026-12-16：以前只改 index_rate 会走到「缺少 model」的 400，
            # 或必须连带传 model 才生效（连带传会触发引擎重载，白等 7 秒）。
            CONFIG["index_rate"] = index_rate
            try:
                pool.set_index_rate(index_rate)
                changed = True
            except Exception:
                pass
        if changed:
            save_config(CONFIG)
            return {"ok": True, "model": CONFIG["model"], "pitch": CONFIG["pitch"],
                    "index_rate": CONFIG["index_rate"],
                    "noise_gate_dbfs": CONFIG["noise_gate_dbfs"],
                    "reloaded": False, "load_ms": 0.0}
        raise HTTPException(400, "缺少 model")
    try:
        models_mod.resolve(name)
    except KeyError:
        raise HTTPException(404, f"没有这个音色：{name}")
    CONFIG["model"] = name
    CONFIG["pitch"] = pitch
    CONFIG["index_rate"] = index_rate
    save_config(CONFIG)
    t0 = time.time()
    try:
        reloaded, load_ms = pool.ensure(name, pitch=pitch, ctx_sec=CONFIG["ctx"],
                                        index_rate=index_rate, x_pad=CONFIG.get("x_pad", 0.1),
                                        ola=bool(CONFIG.get("ola", True)),
                                        ola_ctx_sec=float(CONFIG.get("ola_ctx", 0.08)))
    except Exception as e:
        raise HTTPException(500, f"加载失败：{e}")
    return {"ok": True, "model": name, "pitch": pitch, "index_rate": index_rate,
            "noise_gate_dbfs": CONFIG["noise_gate_dbfs"],
            "reloaded": reloaded, "load_ms": round(load_ms, 1),
            "wall_ms": round((time.time() - t0) * 1000, 1)}


# ---------------- 实时变声 ----------------
@app.post("/api/realtime/start")
def realtime_start(payload: dict = None):
    payload = payload or {}
    cfg = dict(CONFIG)
    cfg.update({k: v for k, v in payload.items() if k in DEFAULT_CONFIG})
    CONFIG.update({k: cfg[k] for k in DEFAULT_CONFIG})
    save_config(CONFIG)
    try:
        return session.start(cfg)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/api/realtime/stop")
def realtime_stop():
    return session.stop()


@app.get("/api/realtime/status")
def realtime_status():
    return session.status()


# ---------------- 文件变声 ----------------
@app.post("/api/convert")
async def convert(file: UploadFile = File(None), path: str = Form(None),
                  model: str = Form(None), pitch: int = Form(None),
                  ctx: float = Form(None), index_rate: float = Form(None)):
    """上传音频（或给服务器上的文件路径）→ 变声 → 返回 wav。"""
    os.makedirs(WORK_DIR, exist_ok=True)
    src = None
    uploaded = False
    try:
        if file is not None and getattr(file, "filename", ""):
            src = os.path.join(WORK_DIR, f"in_{int(time.time()*1000)}_{file.filename}")
            with open(src, "wb") as f:
                f.write(await file.read())
            uploaded = True
        elif path:
            src = os.path.abspath(path)
            if not os.path.exists(src):
                raise HTTPException(404, f"文件不存在：{src}")
        else:
            raise HTTPException(400, "需要上传文件或给 path")
        out = os.path.join(WORK_DIR, f"out_{int(time.time()*1000)}.wav")
        info = converter.convert(
            src, out,
            model=model or CONFIG["model"],
            pitch=int(pitch if pitch is not None else CONFIG["pitch"]),
            ctx=float(ctx if ctx is not None else CONFIG["ctx"]),
            index_rate=float(index_rate if index_rate is not None else CONFIG["index_rate"]),
            block_ms=int(CONFIG["block_ms"]),
            ola=bool(CONFIG.get("ola", True)),
            ola_ctx=float(CONFIG.get("ola_ctx", 0.08)),
            x_pad=float(CONFIG.get("x_pad", 0.1)),
        )
        info["file"] = out
        # 只保留最近 3 份产物（否则每次调用都在 audio\web 里堆一份）
        olds = sorted([f for f in os.listdir(WORK_DIR) if f.startswith("out_")],
                      key=lambda f: os.path.getmtime(os.path.join(WORK_DIR, f)))
        for f in olds[:-3]:
            try:
                os.remove(os.path.join(WORK_DIR, f))
            except Exception:
                pass
        # 上传的临时文件用完就删（否则每次调用都在 audio\web 里堆一份）
        if uploaded:
            try:
                os.remove(src)
            except Exception:
                pass
        return FileResponse(out, media_type="audio/wav", filename="voice_changed.wav",
                            headers={"X-Info": json.dumps(info)})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"变声失败：{e}")


@app.post("/api/selftest")
def selftest(payload: dict = None):
    """通路自检。

    刻意**放到子进程里跑**：自检要开麦克风和输出设备，
    如果和实时变声在同一进程里共用设备，WASAPI 后端会出现
    "WdmSyncIoctl ... GLE = 0x490"（设备刚被别的流用过就起不来）。
    子进程退出后设备彻底释放，实时会话才起得干净。
    """
    payload = payload or {}
    api = int(payload.get("api", CONFIG["api"]))
    import subprocess
    import sys as _sys
    cmd = [_sys.executable, os.path.join(ROOT, "scripts", "voice_changer_rt.py"),
           "--selftest", "--input", payload.get("input") or "default",
           "--output", payload.get("output") or "default", "--api", str(api)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
    except subprocess.TimeoutExpired:
        raise HTTPException(500, "自检超时")
    out = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0
    return {"ok": ok, "returncode": r.returncode, "output": out.strip(),
            "hint": ("链路通" if ok else "没通过，看 output 里的说明")}


# ---------------- 静态 UI ----------------
if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14101)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="服务起来后自动打开浏览器")
    args = ap.parse_args()
    # 线程限制在这里再 apply 一次（torch/faiss 此时已 import），
    # 让状态接口能报出实际生效值。
    _perf_info = _perf.apply()
    print(f"    线程限制      torch={_perf_info.get('torch_threads')} "
          f"faiss={_perf_info.get('faiss_threads')} "
          f"OMP_WAIT_POLICY={_perf_info.get('omp_wait_policy')}")
    if args.open:
        import threading
        import webbrowser

        def _open_later():
            time.sleep(2.5)
            try:
                webbrowser.open(f"http://127.0.0.1:{args.port}/")
            except Exception:
                pass
        threading.Thread(target=_open_later, daemon=True).start()
    print(f"=== 变声服务 ===  http://127.0.0.1:{args.port}/")
    print(f"    API 文档      http://127.0.0.1:{args.port}/docs")
    print(f"    当前音色      {CONFIG['model']} ({CONFIG['pitch']:+d} 半音)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
