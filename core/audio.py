"""音频 I/O：ffmpeg / ffplay / ffprobe 的薄封装。

核心设计：**不假设 ffmpeg 装在系统里**。
按 `.env 的 FFMPEG_DIR` → `项目内 tools/ffmpeg/bin` → `系统 PATH` 的顺序查找，
三处都没有才报错，并给出可操作的修复提示。

ffmpeg 在这里只做两件事：把声卡的数字流按统一格式抓下来、把音频文件推给声卡播放。
（采样是声卡 ADC 干的，不是 ffmpeg 干的。）
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
from pathlib import Path

import config


class FfmpegNotFound(RuntimeError):
    """找不到 ffmpeg 可执行文件。"""


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    raw = config.FFMPEG_DIR
    if raw:
        p = Path(raw).expanduser()
        # 允许填目录，也允许直接填 ffmpeg.exe 的完整路径
        dirs.append(p if p.is_dir() else p.parent)
    dirs.append(config.ROOT / "tools" / "ffmpeg" / "bin")
    return dirs


@functools.lru_cache(maxsize=None)
def _resolve(name: str) -> str:
    exe = name + (".exe" if sys.platform == "win32" else "")
    for d in _candidate_dirs():
        p = d / exe
        if p.is_file():
            return str(p)

    found = shutil.which(name)
    if found:
        return found

    raise FfmpegNotFound(
        f"找不到 {name}{os_ext()}。三种解决方式任选其一：\n"
        f"  1) 在 .env 里设置 FFMPEG_DIR=<ffmpeg 所在的 bin 目录>\n"
        f"  2) 把 ffmpeg 解压到 {config.ROOT / 'tools' / 'ffmpeg'}\n"
        f"  3) 把 ffmpeg 的 bin 目录加进系统 PATH"
    )


def os_ext() -> str:
    return ".exe" if sys.platform == "win32" else ""


def ffmpeg() -> str:
    return _resolve("ffmpeg")


def ffplay() -> str:
    return _resolve("ffplay")


def ffprobe() -> str:
    return _resolve("ffprobe")


# --------------------------------------------------------------------------
# 平台相关的采集参数
# --------------------------------------------------------------------------
def _input_args(device: str) -> list[str]:
    if sys.platform == "win32":
        return ["-f", "dshow", "-i", f"audio={device}"]
    if sys.platform == "darwin":
        return ["-f", "avfoundation", "-i", f":{device}"]
    return ["-f", "alsa", "-i", device]


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


# --------------------------------------------------------------------------
# 对外接口
# --------------------------------------------------------------------------
def version() -> str:
    out = _run([ffmpeg(), "-version"]).stdout
    return out.splitlines()[0] if out else "unknown"


def record(out: Path, seconds: float | None = None, device: str | None = None) -> Path:
    """从麦克风录音，落成 16kHz / 单声道 / 16bit 的 WAV。

    用 WAV(PCM) 而不是 MP3：ASR 之前不做有损压缩，能少一层精度损失。
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error"]
    cmd += _input_args(device or config.MIC_DEVICE)
    cmd += ["-t", str(seconds or config.RECORD_SECONDS)]
    cmd += ["-ar", str(config.SAMPLE_RATE), "-ac", str(config.CHANNELS)]
    cmd += ["-c:a", "pcm_s16le", "-y", str(out)]

    proc = _run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            "录音失败，常见原因是设备名不匹配。\n"
            "先运行 `python main.py devices` 看本机设备名（中文括号要一字不差）。\n"
            f"ffmpeg 输出：\n{proc.stderr.strip()}"
        )
    return out


def play(path: Path) -> None:
    """播放音频文件。ffplay 无窗口、播完自动退出。"""
    cmd = [ffplay(), "-nodisp", "-autoexit", "-loglevel", "error", str(path)]
    _run(cmd)


def duration(path: Path) -> float:
    """返回音频时长（秒），失败返回 0。"""
    cmd = [
        ffprobe(), "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = _run(cmd)
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def is_wav16k_mono(path: Path) -> bool:
    """判断是否已经是 ASR 需要的 16kHz / 单声道 / 16bit WAV。"""
    import wave

    try:
        with wave.open(str(path), "rb") as w:
            return (
                w.getnchannels() == config.CHANNELS
                and w.getsampwidth() == 2
                and w.getframerate() == config.SAMPLE_RATE
            )
    except Exception:                             # noqa: BLE001
        return False


def to_wav16k(src: Path | str, out: Path | None = None) -> Path:
    """把任意音频统一成 16kHz / 单声道 / 16bit WAV。

    已经是目标格式就原样返回，不做多余转码。
    这一步同时让 ASR 不必依赖 PyAV 解码（PyAV 各版本 API 不稳定，
    而 faster-whisper 版本更新往往跟不上，容易踩兼容坑）。
    """
    src = Path(src)
    if is_wav16k_mono(src):
        return src

    target = Path(out) if out else src.with_name(f"{src.stem}_16k.wav")
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(src),
        "-ar", str(config.SAMPLE_RATE), "-ac", str(config.CHANNELS),
        "-c:a", "pcm_s16le", "-y", str(target),
    ]
    proc = _run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"音频转码失败：{proc.stderr.strip()}")
    return target


def concat(parts: list[Path], out: Path) -> Path:
    """把多个音频片段拼成一个（TTS 分块合成后用）。"""
    if len(parts) == 1:
        shutil.copyfile(parts[0], out)
        return out

    listfile = Path(out).with_suffix(".concat.txt")
    listfile.write_text(
        "".join(f"file '{Path(p).resolve().as_posix()}'\n" for p in parts),
        encoding="utf-8",
    )
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(listfile),
        "-c", "copy", "-y", str(out),
    ]
    proc = _run(cmd)
    listfile.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"音频拼接失败：{proc.stderr.strip()}")
    return out


def list_devices() -> str:
    """列出本机可用的采集设备。"""
    if sys.platform == "win32":
        cmd = [ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    elif sys.platform == "darwin":
        cmd = [ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "avfoundation", "-i", ""]
    else:
        cmd = [ffmpeg(), "-hide_banner", "-sources", "alsa"]
    proc = _run(cmd)
    return (proc.stderr or "") + (proc.stdout or "")
