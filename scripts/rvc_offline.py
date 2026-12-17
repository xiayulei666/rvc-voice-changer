#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 Applio 的 RVC 推理核心做离线变声（GPU 可用，torch 2.11+cu128 支持 sm_120）。

用法:
  python rvc_offline.py <输入wav> <输出wav> <模型pth> [index] [pitch] [index_rate]
"""
import os
import sys
import time

# Applio 推理核心位置：相对本文件解析（<项目根>/applio_src），换路径 / 换机器不用改
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "applio_src")
# 先按当前 cwd 解析绝对路径，再 chdir（abspath 依赖 cwd，必须在 chdir 之前算）
IN = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
MODEL = os.path.abspath(sys.argv[3])
INDEX = os.path.abspath(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else ""
PITCH = int(sys.argv[5]) if len(sys.argv) > 5 else 0
IRATE = float(sys.argv[6]) if len(sys.argv) > 6 else 0.75

os.chdir(APP)
sys.path.insert(0, APP)

from rvc.infer.infer import VoiceConverter  # noqa: E402
from rvc.configs.config import inference_config  # noqa: E402

cfg = inference_config()
cfg.device = "cuda"
cfg.is_half = True  # 5070 Ti 上 fp16 更快
print("device:", cfg.device, "half:", cfg.is_half)

vc = VoiceConverter(cfg)
t0 = time.time()
vc.convert_audio(
    audio_input_path=IN,
    audio_output_path=OUT,
    model_path=MODEL,
    index_path=INDEX,
    pitch=PITCH,
    f0_method="rmvpe",
    index_rate=IRATE,
    volume_envelope=1.0,
    protect=0.5,
    hop_length=128,
    embedder_model="contentvec",
    export_format="WAV",
    resample_sr=0,
)
print(f"elapsed {time.time()-t0:.1f}s -> {OUT}")
