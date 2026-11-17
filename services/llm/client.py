from __future__ import annotations

import os
from typing import Any

# .env를 langchain import보다 먼저 적용한다.
import config  # noqa: F401

from langchain_openai import ChatOpenAI


LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
# 추론(reasoning) 모델은 max_tokens 안에서 사고 토큰을 먼저 쓴다.
# 예산이 작으면 JSON 본문이 빈 문자열로 돌아오므로 최소 예산을 보장한다.
LLM_MIN_MAX_TOKENS = int(os.getenv("LLM_MIN_MAX_TOKENS", "4000"))


def create_llm(max_tokens: int, **kwargs: Any) -> ChatOpenAI:
    # 설정이 통일된 LLM 클라이언트를 만듬
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        max_tokens=max(max_tokens, LLM_MIN_MAX_TOKENS),
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        **kwargs,
    )