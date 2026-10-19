"""ASR：faster-whisper 本地语音识别。

Whisper 是一个 Transformer 编码器-解码器：
  音频 → log-Mel 频谱特征 → 编码器 → 解码器逐 token 输出文字。
faster-whisper 是它的 CTranslate2 实现，比官方实现快数倍，CPU + int8 就能跑。

模型是懒加载的：第一次调用才下载/载入，否则连"只想试 TTS"都会被卡住。
首次运行会从 hf-mirror.com 拉模型（small 约 480MB）。
"""

from __future__ import annotations

from pathlib import Path

import config

_model = None
_repo_id = "Systran/faster-whisper-{name}"
_MODEL_FILES = ["*.bin", "*.json", "*.txt"]


def is_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def is_loaded() -> bool:
    return _model is not None


def model_path() -> Path:
    """返回本地模型目录，不存在则先下载。

    刻意用 local_dir 而不是默认的 ~/.cache：
      - Windows 下 HF 缓存靠符号链接，普通用户没权限会失败；
      - 模型跟着项目走，换机器直接拷过去就能用。
    """
    if config.ASR_MODEL_DIR:
        return Path(config.ASR_MODEL_DIR)

    target = config.ROOT / "models" / f"faster-whisper-{config.ASR_MODEL}"
    if (target / "model.bin").is_file():
        return target

    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    print(f"    首次运行，正在下载 ASR 模型 {config.ASR_MODEL}（约 480MB）...")
    snapshot_download(
        repo_id=_repo_id.format(name=config.ASR_MODEL),
        local_dir=str(target),
        allow_patterns=_MODEL_FILES,
    )
    return target


def _load():
    """懒加载模型，全局只载一次。"""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(
            str(model_path()),
            device=config.ASR_DEVICE,
            compute_type=config.ASR_COMPUTE,
        )
    return _model


def _read_wav(path: Path):
    """把 WAV 读成 float32 单声道数组（-1.0 ~ 1.0）。

    刻意不用 PyAV：faster-whisper 1.2 调 av.open(metadata_errors=...)，
    而 PyAV 19 已删掉该参数，直接用会 TypeError。
    faster-whisper 支持传 numpy 数组，跳过它自带的解码即可。
    """
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())

    if width != 2:
        raise RuntimeError(f"只支持 16bit PCM，当前是 {width * 8}bit")

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data


def transcribe(path: Path | str) -> str:
    """把音频文件转成文字。

    vad_filter=True 会先用 VAD 掐掉静音段，既能提速，也能避免
    Whisper 在静音上"幻听"出莫名其妙的句子。
    """
    from core import audio

    model = _load()
    src = Path(path)

    tmp: Path | None = None
    if not audio.is_wav16k_mono(src):
        tmp = audio.to_wav16k(src, config.OUTPUT_DIR / "_asr_input_16k.wav")

    try:
        samples = _read_wav(tmp or src)
        segments, _info = model.transcribe(
            samples,
            language=config.ASR_LANGUAGE or None,
            beam_size=5,
            vad_filter=True,
        )
        # segments 是生成器，必须迭代完，识别才真正发生
        return "".join(seg.text for seg in segments).strip()
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
