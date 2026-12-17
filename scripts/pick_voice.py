#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""交互式选择音色 + 变调，写进 voice_changer.conf。

变调档位名说「程序会对你做什么」：
    不变调        = 只换音色，音高不动（适合本来就是女声的人）
    变女声(+12)   = 男声输入自动升 12 个半音 → 典型女声音高
    变男声(-12)   = 女声输入自动降 12 个半音 → 典型男声音高
    自定义        = 自己填 -12 ~ +12
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONF = os.path.join(ROOT, "voice_changer.conf")


def list_models():
    base = os.path.join(ROOT, "models", "rvc")
    out = []
    for d in (base, os.path.join(base, "candidates")):
        if not os.path.isdir(d):
            continue
        for entry in sorted(os.listdir(d)):
            if entry.lower().endswith(".pth"):
                name, p = entry[:-4], os.path.join(d, entry)
            else:
                p = os.path.join(d, entry, entry + ".pth")
                name = entry
            if os.path.exists(p):
                out.append(name)
    return out


PITCH_PRESETS = [
    ("不变调 (0)", 0),
    ("变女声 (+12 半音)", 12),
    ("变男声 (-12 半音)", -12),
]


def ask(prompt):
    """读一行输入。管道输入到头（EOF）时返回空串，不炸。"""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def main():
    models = list_models()
    if not models:
        print("没找到任何音色模型")
        return 1
    print("可用音色：")
    for i, m in enumerate(models, 1):
        print(f"  [{i}] {m}")
    raw = ask("选哪个音色？(编号) ")
    try:
        idx = int(raw)
        model = models[idx - 1]
    except (ValueError, IndexError):
        print("输入无效，退出")
        return 1

    print("\n变调：")
    for i, (name, val) in enumerate(PITCH_PRESETS, 1):
        print(f"  [{i}] {name}")
    print("  [4] 自定义 (-12 ~ +12)")
    raw = ask("选变调档位？(编号) ")
    try:
        p = int(raw)
    except ValueError:
        print("输入无效，退出")
        return 1
    if p == 4:
        try:
            pitch = int(ask("填半音数 (-12 ~ +12)："))
        except ValueError:
            print("输入无效，退出")
            return 1
        pitch = max(-12, min(12, pitch))
    elif 1 <= p <= 3:
        pitch = PITCH_PRESETS[p - 1][1]
    else:
        print("输入无效，退出")
        return 1

    with open(CONF, "w", encoding="utf-8") as f:
        f.write("# 实时变声器设置（改完直接生效，不用改代码）\n")
        f.write(f"model={model}\n")
        f.write(f"pitch={pitch}\n")
    print(f"\n已保存: 音色={model}  变调={pitch:+d} 半音")
    print(f"配置文件: {CONF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
