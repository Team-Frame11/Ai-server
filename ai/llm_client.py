from __future__ import annotations

import os
from typing import Any

from langchain_openai import ChatOpenAI

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-nano-4b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "dummy")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "0"))


def create_llm(max_tokens: int, **kwargs: Any) -> ChatOpenAI:
    # 설정이 통일된 LLM 클라이언트를 만듬
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        max_tokens=max_tokens,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        **kwargs,
    )
