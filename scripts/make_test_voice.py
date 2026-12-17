#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 Windows SAPI 中文语音合成测试语音（16bit WAV，供变声器测试用）。"""
import os
import sys
import wave

from System.Speech import SpeechSynthesizer
from System.Speech.AudioFormat import SpeechAudioFormatInfo
from System.Speech.AudioFormat import EncodingFormat
from System.Speech.AudioFormat import WaveFormat

TEXT = ("你好，今天我们来测试一下实时变声的效果。"
        "这是一段中文测试语音，包含数字和英文混排：1234，Hello World。"
        "请注意听声音的音色是否自然，有没有人声残留，有没有爆音和金属感。")

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio", "test_zh.wav")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

synth = SpeechSynthesizer()
synth.SelectVoice("Microsoft Huihui Desktop")
synth.Rate = 0

fmt = SpeechAudioFormatInfo(
    24000,  # sampling rate
    16,     # bits per sample
    AudioChannelCount.Mono,
    WaveFormat.Pcm,
    EncodingFormat.Null,
)
synth.SetOutputToWaveFile(out, fmt)
synth.Speak(TEXT)
synth.SetOutputToNull()

with wave.open(out, "rb") as w:
    print(f"wrote {out}: {w.getframerate()}Hz {w.getnchannels()}ch "
          f"{w.getsampwidth()*8}bit {w.getnframes()/w.getframerate():.2f}s")
