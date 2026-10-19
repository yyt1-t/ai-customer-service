"""集中配置。

所有可调参数都收敛在这个文件里，换模型 / 换供应商 / 换音色只改这里和 .env，
业务代码不需要动。这就是"每一层都可替换"的落地方式。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
except ImportError:  # 没装 python-dotenv 也不影响使用：下面自带一个极简解析器
    def load_dotenv(path=None, **_kwargs):
        """极简 .env 解析：KEY=VALUE，忽略注释和空行，已有环境变量优先。"""
        p = Path(path) if path else ROOT / ".env"
        if not p.is_file():
            return False
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.split(" #")[0].strip().strip("\"'")
            os.environ.setdefault(key, val)
        return True


load_dotenv(ROOT / ".env")

# HuggingFace 走国内镜像（模型下载用），已有设置则不覆盖
os.environ.setdefault("HF_ENDPOINT", os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
# hf-mirror 不代理 Xet 存储后端（cas-server.xethub.hf.co），
# 不关掉会报 401 Unauthorized，必须强制走普通 HTTP 下载
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _env(key: str, default: str = "") -> str:
    return (os.getenv(key) or default).strip()


# --------------------------------------------------------------------------
# ffmpeg：不装系统，靠路径解析
# 优先级：.env 的 FFMPEG_DIR > 项目内 tools/ffmpeg/bin > 系统 PATH
# FFMPEG_DIR 可以填目录，也可以直接填 ffmpeg.exe 的完整路径
# --------------------------------------------------------------------------
FFMPEG_DIR = _env("FFMPEG_DIR")

# --------------------------------------------------------------------------
# 采集（录音）
# --------------------------------------------------------------------------
MIC_DEVICE = _env("MIC_DEVICE", "麦克风阵列 (Realtek(R) Audio)")
RECORD_SECONDS = int(_env("RECORD_SECONDS", "6"))
SAMPLE_RATE = 16000          # 16kHz 是主流 ASR 的输入标准
CHANNELS = 1                 # 单声道

# --------------------------------------------------------------------------
# ASR：faster-whisper
# small 模型约 480MB，CPU + int8 足够跑实时；想要更快用 base/tiny，更准用 medium
# --------------------------------------------------------------------------
ASR_MODEL = _env("ASR_MODEL", "small")
ASR_DEVICE = _env("ASR_DEVICE", "cpu")
ASR_COMPUTE = _env("ASR_COMPUTE", "int8")
ASR_LANGUAGE = _env("ASR_LANGUAGE", "zh")
# 模型落盘位置。留空则用 项目/models/faster-whisper-<ASR_MODEL>
# 放在项目内而不是 ~/.cache，可以避开 Windows 下建符号链接要权限的问题，
# 项目也更好拷走。想复用已有缓存就填绝对路径。
ASR_MODEL_DIR = _env("ASR_MODEL_DIR")

# --------------------------------------------------------------------------
# LLM：任何 OpenAI 兼容接口都能用
# 阿里云百炼      https://dashscope.aliyuncs.com/compatible-mode/v1   qwen-plus
# DeepSeek       https://api.deepseek.com/v1                         deepseek-chat
# 智谱           https://open.bigmodel.cn/api/paas/v4                glm-4-flash
# --------------------------------------------------------------------------
LLM_BASE_URL = _env("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
LLM_API_KEY = _env("LLM_API_KEY")
LLM_MODEL = _env("LLM_MODEL", "qwen-plus")
HISTORY_TURNS = int(_env("HISTORY_TURNS", "6"))   # 保留最近几轮上下文

DEFAULT_PROMPT = (
    "你是电商客服。用口语说话，最多两句话、40 字以内，不要用列表和表情。"
    "不要编造订单、物流、退款等信息，需要时请用户提供订单号。"
)
SYSTEM_PROMPT = _env("SYSTEM_PROMPT", DEFAULT_PROMPT)

# --------------------------------------------------------------------------
# TTS：edge-tts（免费，但必须 >= 7.3.0，旧的 7.2.x 已因微软改接口而 403）
# 常用中文音色：
#   zh-CN-XiaoxiaoNeural  女声，自然（推荐客服）
#   zh-CN-YunxiNeural     男声，活泼
#   zh-CN-YunjianNeural   男声，沉稳
#   zh-CN-XiaoyiNeural    女声，年轻
# --------------------------------------------------------------------------
TTS_VOICE = _env("TTS_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_RATE = _env("TTS_RATE", "+0%")       # 语速，例如 "+10%"
TTS_VOLUME = _env("TTS_VOLUME", "+0%")
TTS_PROXY = _env("TTS_PROXY")            # 需要代理时填 http://127.0.0.1:7890
TTS_MAX_CHARS = int(_env("TTS_MAX_CHARS", "1200"))   # 单次合成上限，超了自动分块

# --------------------------------------------------------------------------
# 输出目录
# --------------------------------------------------------------------------
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
