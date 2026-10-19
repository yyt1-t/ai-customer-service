"""AI 客服语音助手 —— 入口。

    python main.py check            环境自检（先跑这个）
    python main.py devices          列出麦克风设备名
    python main.py voices           列出可用中文音色
    python main.py say "你好"        文字 -> 语音播放（不需要 API Key）
    python main.py chat             纯文字多轮对话（测 LLM）
    python main.py voice            完整语音对话（录音 -> ASR -> LLM -> TTS -> 播放）

整条链路：麦克风 ->(ffmpeg)-> 16k WAV ->(ASR)-> 文字 ->(LLM)-> 回复 ->(TTS)-> mp3 ->(ffplay)-> 扬声器
"""

from __future__ import annotations

import argparse
import sys
import time

import config
from core import asr, audio, llm, tts

LINE = "=" * 58


def _header(title: str) -> str:
    return f"\n{LINE}\n{title}\n{LINE}"


# --------------------------------------------------------------------------
# check：环境自检
# --------------------------------------------------------------------------
def cmd_check() -> int:
    print(_header("环境自检"))
    print(f"Python      {sys.version.split()[0]}   {sys.executable}")
    print(f"项目目录    {config.ROOT}")

    print("\n[1] 音频工具链")
    all_ok = True
    for name in ("ffmpeg", "ffplay", "ffprobe"):
        try:
            print(f"    {name:<8} [ok] {getattr(audio, name)()}")
        except audio.FfmpegNotFound as exc:
            all_ok = False
            print(f"    {name:<8} [!!] {exc}")
    if all_ok:
        print(f"    版本      {audio.version()}")

    print("\n[2] 依赖")
    print(f"    edge-tts       {tts.installed_version()}")
    warn = tts.check_version()
    if warn:
        print(f"    {'':<15}[!!] {warn}")
    try:
        import openai
        print(f"    openai         {openai.__version__}")
    except ImportError:
        print("    openai         [!!] 未安装")
    print(f"    faster-whisper {'已安装' if asr.is_installed() else '[!!] 未安装'}"
          f"  (模型 {config.ASR_MODEL}, {config.ASR_DEVICE}/{config.ASR_COMPUTE})")

    print("\n[3] 大模型配置")
    if llm.is_ready():
        print(f"    base_url   {config.LLM_BASE_URL}")
        print(f"    model      {config.LLM_MODEL}")
        print(f"    api_key    [ok] 已配置（{config.LLM_API_KEY[:6]}...）")
    else:
        print("    api_key    [!!] 未配置，chat / voice 模式不可用")
        print("               在 .env 里填 LLM_API_KEY 即可")

    print("\n[4] 语音合成连通性")
    try:
        voices = tts.list_voices("zh-CN")
        print(f"    [ok] 可连通，中文音色 {len(voices)} 个")
    except Exception as exc:                      # noqa: BLE001
        print(f"    [!!] {exc}")
        print("         若长期失败，可能是网络出口受限，试试 .env 里配 TTS_PROXY")

    print(f"\n{LINE}")
    print("结论：能跑 say 说明 TTS 通了；能跑 chat 说明大模型通了；两者都通再跑 voice。")
    return 0


# --------------------------------------------------------------------------
# devices / voices
# --------------------------------------------------------------------------
def cmd_devices() -> int:
    print(_header("本机采集设备"))
    print(audio.list_devices())
    print("把上面 audio 那一行的名字原样填进 .env 的 MIC_DEVICE（含中文括号）。")
    return 0


def cmd_voices() -> int:
    print(_header("中文音色"))
    for name, gender in tts.list_voices("zh-CN"):
        print(f"    {name:<34} {gender}")
    print("\n把想用的填进 .env 的 TTS_VOICE。")
    return 0


# --------------------------------------------------------------------------
# say：文字 -> 语音
# --------------------------------------------------------------------------
def cmd_say(text: str) -> int:
    print(_header("文字转语音"))
    out = config.OUTPUT_DIR / "say.mp3"
    t0 = time.perf_counter()
    path = tts.synthesize(text, out)
    t1 = time.perf_counter()
    print(f"    音色 {config.TTS_VOICE}")
    print(f"    文件 {path}")
    print(f"    时长 {audio.duration(path):.1f}s，合成耗时 {t1 - t0:.2f}s")
    print("    播放中 ...")
    audio.play(path)
    return 0


# --------------------------------------------------------------------------
# chat：纯文字对话
# --------------------------------------------------------------------------
def cmd_chat() -> int:
    session = llm.Session()
    print(_header("纯文字对话（exit 退出）"))
    while True:
        try:
            user = input("\n你   > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user.lower() in {"exit", "quit", "q"}:
            break
        if not user:
            continue
        try:
            answer = session.ask(user)
        except RuntimeError as exc:
            print(f"[!!] {exc}")
            continue
        print(f"客服 > {answer}")
    return 0


# --------------------------------------------------------------------------
# voice：完整链路
# --------------------------------------------------------------------------
def cmd_voice() -> int:
    if not llm.is_ready():
        print("[!!] 未配置 LLM_API_KEY，无法进行对话。先在 .env 里填 key，")
        print("     或者先用 `python main.py say \"你好\"` 验证 TTS。")
        return 1

    session = llm.Session()
    print(_header("语音对话"))
    print(f"    麦克风   {config.MIC_DEVICE}")
    print(f"    音色     {config.TTS_VOICE}")
    print(f"    录长     {config.RECORD_SECONDS} 秒/次")
    print("\n    按 Enter 开始说话，Ctrl+C 退出。")
    print("    首次运行 ASR 会下载模型（约 480MB），耐心等一下。")

    turn = 0
    while True:
        try:
            input("\n[Enter] 开始说话 >>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        turn += 1
        wav = config.OUTPUT_DIR / f"in_{turn:02d}.wav"
        mp3 = config.OUTPUT_DIR / f"reply_{turn:02d}.mp3"

        try:
            print(f"    录音 {config.RECORD_SECONDS} 秒 ...", flush=True)
            t0 = time.perf_counter()
            audio.record(wav)

            t1 = time.perf_counter()
            print("    识别中 ...", flush=True)
            text = asr.transcribe(wav)

            t2 = time.perf_counter()
            if not text:
                print("    （没听清，再说一次）")
                continue
            print(f"    你说：{text}")

            print("    思考中 ...", flush=True)
            answer = session.ask(text)

            t3 = time.perf_counter()
            print(f"    客服：{answer}")

            print("    合成中 ...", flush=True)
            tts.synthesize(answer, mp3)

            t4 = time.perf_counter()
        except RuntimeError as exc:
            print(f"[!!] {exc}")
            continue
        except KeyboardInterrupt:
            print()
            break

        print(f"    播放中 ...   [ASR {t2 - t1:.2f}s | LLM {t3 - t2:.2f}s | TTS {t4 - t3:.2f}s]")
        audio.play(mp3)
        print(f"    本轮总耗时 {time.perf_counter() - t0:.2f}s")

    return 0


# --------------------------------------------------------------------------
def _init_console() -> None:
    """统一输出编码，避免中文乱码。

    Windows 上要分两种情况，不能一刀切：
      - 直接跑在终端里（isatty=True）：把控制台代码页切成 65001，按 UTF-8 输出；
      - 被 IDE / 管道捕获（isatty=False）：保持系统编码（中文系统是 GBK）。
        因为解码发生在父进程那一侧，这里擅自改成 UTF-8 反而会显示成乱码。
    """
    if sys.platform == "win32" and sys.stdout.isatty():
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:                     # noqa: BLE001
            pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:                 # noqa: BLE001
                pass
    else:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors="replace")
            except Exception:                 # noqa: BLE001
                pass


def main() -> int:
    _init_console()

    parser = argparse.ArgumentParser(
        description="AI 客服语音助手（ffmpeg + faster-whisper + LLM + edge-tts）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("check", help="环境自检")
    sub.add_parser("devices", help="列出麦克风设备名")
    sub.add_parser("voices", help="列出可用中文音色")
    p_say = sub.add_parser("say", help="文字转语音并播放")
    p_say.add_argument("text", help="要朗读的文字")
    sub.add_parser("chat", help="纯文字多轮对话")
    sub.add_parser("voice", help="完整语音对话")

    args = parser.parse_args()
    handlers = {
        "check": cmd_check,
        "devices": cmd_devices,
        "voices": cmd_voices,
        "say": lambda: cmd_say(args.text),
        "chat": cmd_chat,
        "voice": cmd_voice,
    }
    if not args.cmd:
        parser.print_help()
        return 0

    try:
        return handlers[args.cmd]()
    except audio.FfmpegNotFound as exc:
        print(f"[!!] {exc}")
        return 1
    except KeyboardInterrupt:
        print("\n已退出。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
