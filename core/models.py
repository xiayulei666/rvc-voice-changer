# -*- coding: utf-8 -*-
"""音色模型的发现、解析与元信息。

模型文件放在：
    models\\rvc\\<名字>.pth + <名字>.index            （主目录）
    models\\rvc\\candidates\\<名字>\\<名字>.pth + .index （候选）
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "rvc")
META_PATH = os.path.join(MODEL_DIR, "models_meta.json")

# 已知来源与许可（手工整理；许可原文见 README）
BUILTIN_META = {
    "dafeiyu": {
        "source": "HF YukiKaze1337/DaFeiYu_rvc_v2_40k",
        "license": "MIT",
        "license_note": "MIT 许可",
    },
    "TalkTalkAI": {
        "source": "HF kevinwang676/RVC-models",
        "license": "MIT",
        "license_note": "MIT 许可（仓库 cardData 标注）",
    },
    "YunXi": {
        "source": "HF ykk648/rvc_models",
        "license": "未声明",
        "license_note": "仓库无 README / 无 LICENSE → 默认版权保留，仅供个人试听",
    },
    "YalinYujie": {
        "source": "HF chaye741/RVC-Voice-Models",
        "license": "未声明",
        "license_note": "仓库无 README / 无 LICENSE，来源不明，仅供个人试听",
    },
    "Xuejie": {
        "source": "HF chaye741/RVC-Voice-Models",
        "license": "未声明",
        "license_note": "仓库无 README / 无 LICENSE，来源不明，仅供个人试听",
    },
}


def _load_meta_file():
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _ckpt_meta(pth):
    """读 checkpoint 头信息（version / sr / 训练轮数），失败就返回空。"""
    out = {}
    try:
        import torch
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            out["version"] = str(ck.get("version", ""))
            out["sr"] = str(ck.get("sr", ""))
            out["info"] = str(ck.get("info", ""))
            cfg = ck.get("config")
            if isinstance(cfg, (list, tuple)) and cfg:
                out["sample_rate"] = int(cfg[-1])
            out["use_f0"] = bool(ck.get("f0", 0))
    except Exception as e:
        out["error"] = str(e)[:120]
    return out


_CACHE = {"t": 0, "rows": []}


def discover(max_age=60):
    """列出所有可用音色 → [{name, pth, index, size_pth, size_index, ...}]

    带缓存：读 checkpoint 头要 torch.load 整个 .pth（5 个模型 ≈ 10 秒），
    Web UI 首屏不能等这个。
    """
    import time as _t
    now = _t.time()
    if _CACHE["rows"] and now - _CACHE["t"] < max_age:
        return _CACHE["rows"]
    rows = _discover()
    _CACHE["t"] = now
    _CACHE["rows"] = rows
    return rows


def _discover():
    meta_all = dict(BUILTIN_META)
    meta_all.update(_load_meta_file())
    rows = []
    for d in (MODEL_DIR, os.path.join(MODEL_DIR, "candidates")):
        if not os.path.isdir(d):
            continue
        for entry in sorted(os.listdir(d)):
            if entry.lower().endswith(".pth"):
                name, p = entry[:-4], os.path.join(d, entry)
                idx = os.path.join(d, entry[:-4] + ".index")
            else:
                p = os.path.join(d, entry, entry + ".pth")
                idx = os.path.join(d, entry, entry + ".index")
                name = entry
            if not os.path.exists(p):
                continue
            m = meta_all.get(name, {})
            item = {
                "name": name,
                "pth": p,
                "index": idx if os.path.exists(idx) else "",
                "size_pth": os.path.getsize(p),
                "size_index": os.path.getsize(idx) if os.path.exists(idx) else 0,
                "source": m.get("source", ""),
                "license": m.get("license", "未知"),
                "license_note": m.get("license_note", ""),
            }
            item.update({k: v for k, v in _ckpt_meta(p).items()})
            rows.append(item)
    return rows


def resolve(name):
    """音色名 → (pth 路径, index 路径)。找不到抛 KeyError。"""
    name = (name or "dafeiyu").strip()
    for p in (os.path.join(MODEL_DIR, name + ".pth"),
              os.path.join(MODEL_DIR, "candidates", name, name + ".pth")):
        if os.path.exists(p):
            idx = p[:-4] + ".index"
            return p, (idx if os.path.exists(idx) else "")
    raise KeyError(name)
