"""LLM：任何 OpenAI 兼容接口都能用（qwen / deepseek / glm / gpt 都行）。

它在这里的唯一职责是"决定说什么"——不查数据库、不做事实校验，
所以客服场景的事实约束要靠 system prompt，或者外挂知识库（RAG）。
"""

from __future__ import annotations

import config

_client = None


def is_ready() -> bool:
    return bool(config.LLM_API_KEY)


def _get_client():
    global _client
    if _client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError('未安装 openai，执行：pip install "openai>=1.30"') from exc

        if not config.LLM_API_KEY:
            raise RuntimeError(
                "未配置 LLM_API_KEY。\n"
                "在项目根目录的 .env 里填：\n"
                "  LLM_API_KEY=sk-你的key\n"
                "  LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n"
                "  LLM_MODEL=qwen-plus"
            )
        _client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    return _client


class Session:
    """一次对话会话，负责维护多轮上下文。

    上下文是"钉"在客户端这边的：每次请求都把整个 messages 数组发过去，
    服务端不记状态。所以轮次一多，token 费用和延迟都会涨，需要裁剪。
    """

    def __init__(self, system_prompt: str | None = None) -> None:
        self._messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt or config.SYSTEM_PROMPT}
        ]

    @property
    def messages(self) -> list[dict[str, str]]:
        return self._messages

    def reset(self) -> None:
        self._messages = self._messages[:1]

    def _trim(self) -> None:
        """只保留最近 N 轮，防止上下文无限膨胀。"""
        keep = max(1, config.HISTORY_TURNS) * 2      # 一问一答算一轮
        if len(self._messages) > keep + 1:
            self._messages = [self._messages[0]] + self._messages[-keep:]

    def ask(self, user_text: str) -> str:
        user_text = (user_text or "").strip()
        if not user_text:
            return ""

        self._messages.append({"role": "user", "content": user_text})
        try:
            resp = _get_client().chat.completions.create(
                model=config.LLM_MODEL,
                messages=self._messages,
                temperature=0.7,
            )
            answer = (resp.choices[0].message.content or "").strip()
        except Exception as exc:                      # noqa: BLE001
            self._messages.pop()                      # 失败就别把这条留在上下文里
            raise RuntimeError(
                f"LLM 调用失败：{exc}\n"
                f"当前配置 base_url={config.LLM_BASE_URL} model={config.LLM_MODEL}\n"
                "检查：key 是否正确、模型名是否支持、账户是否有余额。"
            ) from exc

        self._messages.append({"role": "assistant", "content": answer})
        self._trim()
        return answer
