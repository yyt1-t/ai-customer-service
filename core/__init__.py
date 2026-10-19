"""AI 客服语音助手 —— 核心模块。

刻意不在这里 import 子模块：
各层依赖不同（ffmpeg / whisper / openai / edge-tts），
统一导入会导致"缺一个依赖就全盘起不来"，自检也就失去意义了。
需要哪层就 `from core import audio`。
"""
