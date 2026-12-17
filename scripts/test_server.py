# -*- coding: utf-8 -*-
"""变声服务的端到端自测（真起服务、真调接口、真变声）。

用法: python test_server.py
"""
import io
import json
import os
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:14101"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "audio", "test_zh.wav")


def req(path, data=None, method=None, headers=None):
    url = BASE + path
    body = None
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    if data is not None:
        body = json.dumps(data).encode("utf-8")
    r = urllib.request.Request(url, data=body, headers=h,
                               method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            raw = resp.read()
            ct = resp.headers.get("Content-Type", "")
            if "json" in ct:
                return json.loads(raw.decode("utf-8")), raw
            return {"_bytes": len(raw), "content_type": ct}, raw
    except urllib.error.HTTPError as e:
        return {"_error": e.code, "body": e.read().decode("utf-8", "replace")[:400]}, b""


def multipart(path, fields, file_field, file_path):
    boundary = "----vcdemo1234567890"
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f"--{boundary}\r\n".encode())
        buf.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        buf.write(f"{v}\r\n".encode())
    with open(file_path, "rb") as f:
        data = f.read()
    buf.write(f"--{boundary}\r\n".encode())
    buf.write(f'Content-Disposition: form-data; name="{file_field}"; '
              f'filename="{os.path.basename(file_path)}"\r\n'.encode())
    buf.write(b"Content-Type: audio/wav\r\n\r\n")
    buf.write(data)
    buf.write(f"\r\n--{boundary}--\r\n".encode())
    r = urllib.request.Request(BASE + path, data=buf.getvalue(),
                               headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                               method="POST")
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            raw = resp.read()
            return {"_bytes": len(raw), "content_type": resp.headers.get("Content-Type", "")}, raw
    except urllib.error.HTTPError as e:
        return {"_error": e.code, "body": e.read().decode("utf-8", "replace")[:400]}, b""


def main():
    ok = True
    print("=== 1. health ===")
    j, _ = req("/api/health")
    print(json.dumps({k: j.get(k) for k in ("ok", "name", "port", "model_loaded")},
                     ensure_ascii=False))

    print("\n=== 2. devices ===")
    j, _ = req("/api/devices")
    print(f"默认输入: [{j['default_input']}] {j['default_input_name']}")
    print(f"默认输出: [{j['default_output']}] {j['default_output_name']}")

    print("\n=== 3. models ===")
    j, _ = req("/api/models")
    for m in j:
        print(f"  {m['name']:<14} {m.get('sample_rate','?')}Hz  {m['license']:<6} "
              f"{(m['size_pth']/1e6):.0f}MB  index={(m['size_index']/1e6):.0f}MB")

    print("\n=== 4. 切换音色 (TalkTalkAI +12) ===")
    t0 = time.time()
    j, _ = req("/api/voice", {"model": "TalkTalkAI", "pitch": 12})
    print(json.dumps(j, ensure_ascii=False))
    if j.get("_error"):
        ok = False

    print("\n=== 5. 文件变声 ===")
    j, raw = multipart("/api/convert",
                       {"model": "TalkTalkAI", "pitch": "12", "index_rate": "0.75"},
                       "file", SRC)
    print(json.dumps(j, ensure_ascii=False))
    if j.get("_error"):
        ok = False
    else:
        out = os.path.join(ROOT, "audio", "web", "selftest_convert.wav")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(raw)
        import numpy as np
        import soundfile as sf
        y, sr = sf.read(out, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        n = min(len(y), int(sr * 5))
        z = y[:n] * np.hanning(n)
        S = np.abs(np.fft.rfft(z)) + 1e-12
        f = np.fft.rfftfreq(n, 1 / sr)
        print(f"  输出 {len(y)/sr:.2f}s @{sr}Hz  rms={float(np.sqrt(np.mean(y**2))):.4f}  "
              f"谱质心={float((f*S).sum()/S.sum()):.0f}Hz  (原声 2061Hz)")

    print("\n=== 6. 通路自检（默认设备） ===")
    j, _ = req("/api/selftest", {"api": 2})
    print(json.dumps(j, ensure_ascii=False))

    print("\n=== 7. 实时变声 start ===")
    j, _ = req("/api/realtime/start", {"input": "default", "output": "default",
                                        "api": 2, "block_ms": 150, "ctx": 0.1,
                                        "model": "TalkTalkAI", "pitch": 12})
    print(json.dumps(j.get("devices", j), ensure_ascii=False))
    if j.get("_error") or j.get("error") or j.get("state") == "error":
        ok = False
        print("  启动失败:", j.get("error") or j.get("body") or j.get("_error"))
    else:
        time.sleep(6)
        s, _ = req("/api/realtime/status")
        print(f"  6 秒后状态: 运行中={s['running']} 块数={s['blocks']} "
              f"平均耗时={s['avg_proc_ms']:.1f}ms 欠载={s['underrun']} 丢弃={s['late']}")
        j2, _ = req("/api/realtime/stop")
        print("  已停止:", j2.get("state"))

    print("\n=== 8. UI 首页 ===")
    r = urllib.request.Request(BASE + "/")
    with urllib.request.urlopen(r, timeout=20) as resp:
        html = resp.read().decode("utf-8", "replace")
    print(f"  HTTP {resp.status}  长度 {len(html)}  含标题「变声」: {'<title>变声</title>' in html}")

    print("\n结果:", "全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
