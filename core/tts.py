"""TTS：edge-tts（微软 Edge「大声朗读」功能的 WebSocket 后端）。

⚠️ 这是社区逆向封装，不是官方 API：
   - 无 SLA、无配额承诺，微软改一次协议就可能失效；
   - 2026-10 微软把服务迁到 v2 并更换了 Sec-MS-GEC 令牌算法，
     edge-tts <= 7.2.8 会全部握手 403，**必须 >= 7.3.0**；
   - 商业项目请换 Azure 官方 Speech / 阿里云 / 火山等有合同的服务。

对外只暴露一个 synthesize(text, out_path) -> Path，
换供应商时只改这个文件，上层的 main.py 完全不用动。
"""

from __future__ import annotations

import asyncio
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path

import config
from core import audio

MIN_VERSION = (7, 3, 0)
_SENT_END = "。！？!?；;…\n"


def installed_version() -> str:
    try:
        return pkg_version("edge-tts")
    except PackageNotFoundError:
        return "未安装"


def _version_tuple(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for seg in text.split("."):
        digits = "".join(c for c in seg if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_version() -> str | None:
    """版本过低时返回告警文本，正常返回 None。"""
    cur = installed_version()
    if cur == "未安装":
        return "edge-tts 未安装，执行：pip install -U \"edge-tts>=7.3.0\""
    if _version_tuple(cur) < MIN_VERSION:
        return (
            f"edge-tts 版本过低（{cur}）。微软 2026-10 迁移了朗读接口，"
            f"旧版会 403，请执行：pip install -U \"edge-tts>=7.3.0\""
        )
    return None


# --------------------------------------------------------------------------
# 内部实现
# --------------------------------------------------------------------------
def _split(text: str, limit: int) -> list[str]:
    """按句末标点把长文本切成不超过 limit 的块。

    服务端对单次会话的内容量有隐性限制，整篇长文会被中途掐断，
    所以宁可分块多次合成，也不要一次塞进去。
    """
    text = text.strip()
    if len(text) <= limit:
        return [text]

    sentences: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in _SENT_END:
            sentences.append(buf)
            buf = ""
    if buf.strip():
        sentences.append(buf)

    chunks: list[str] = []
    cur = ""
    for s in sentences:
        while len(s) > limit:              # 单句本身超长就硬切
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:limit])
            s = s[limit:]
        if cur and len(cur) + len(s) > limit:
            chunks.append(cur)
            cur = ""
        cur += s
    if cur.strip():
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


async def _save_async(text: str, out_path: Path, voice: str) -> None:
    import edge_tts                      # 延迟导入：没装也能跑 `check` 报错而不是崩

    kwargs: dict = {"rate": config.TTS_RATE, "volume": config.TTS_VOLUME}
    if config.TTS_PROXY:
        kwargs["proxy"] = config.TTS_PROXY
    communicate = edge_tts.Communicate(text, voice, **kwargs)
    await communicate.save(str(out_path))


def _synthesize_one(text: str, out_path: Path, voice: str) -> Path:
    try:
        asyncio.run(_save_async(text, out_path, voice))
    except Exception as exc:                      # noqa: BLE001
        msg = str(exc)
        if "403" in msg or "Invalid response status" in msg:
            raise RuntimeError(
                "edge-tts 握手被拒（403）。通常是版本过旧或微软再次调整了接口。\n"
                f"当前版本：{installed_version()}，要求 >= 7.3.0。\n"
                "尝试：pip install -U \"edge-tts>=7.3.0\"\n"
                "若仍失败，说明该网络出口被限制，可在 .env 里配 TTS_PROXY 走代理。"
            ) from exc
        raise RuntimeError(f"语音合成失败：{msg}") from exc
    return out_path


# --------------------------------------------------------------------------
# 对外接口
# --------------------------------------------------------------------------
def synthesize(text: str, out_path: Path | str, voice: str | None = None) -> Path:
    """文字转语音，返回落盘的 mp3 路径。文本过长会自动分块再拼接。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("要合成的文本为空")

    warn = check_version()
    if warn:
        raise RuntimeError(warn)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_voice = voice or config.TTS_VOICE

    chunks = _split(text, config.TTS_MAX_CHARS)
    if len(chunks) == 1:
        return _synthesize_one(chunks[0], out_path, use_voice)

    parts_dir = out_path.parent / "_tts_parts"
    parts_dir.mkdir(exist_ok=True)
    parts: list[Path] = []
    try:
        for i, chunk in enumerate(chunks):
            part = parts_dir / f"part_{i:03d}.mp3"
            _synthesize_one(chunk, part, use_voice)
            parts.append(part)
        return audio.concat(parts, out_path)
    finally:
        for p in parts:
            p.unlink(missing_ok=True)
        try:
            parts_dir.rmdir()
        except OSError:
            pass


async def _voices_async() -> list[dict]:
    import edge_tts

    kwargs = {"proxy": config.TTS_PROXY} if config.TTS_PROXY else {}
    return await edge_tts.list_voices(**kwargs)


def list_voices(locale_prefix: str = "zh-CN") -> list[tuple[str, str]]:
    """列出可用音色，返回 [(ShortName, Gender), ...]。用于自检和换音色。"""
    voices = asyncio.run(_voices_async())
    rows = []
    for v in voices:
        name = v.get("ShortName", "")
        if name.startswith(locale_prefix):
            rows.append((name, v.get("Gender", "")))
    return sorted(rows)
