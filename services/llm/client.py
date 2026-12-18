from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

# .env를 langchain import보다 먼저 적용한다.
import config  # noqa: F401

from langchain_openai import ChatOpenAI
from openai import APIError, BadRequestError

logger = logging.getLogger(__name__)


LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5.4-mini")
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


def json_schema(name: str, description: str, properties: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": name,
        "description": description,
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


async def ainvoke_structured(
    llm: ChatOpenAI,
    messages: List[Any],
    schema: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Any]:
    try:
        result = await llm.with_structured_output(
            schema, method="json_schema", strict=True, include_raw=True
        ).ainvoke(messages)
    except Exception as e:
        if isinstance(e, APIError) and not isinstance(e, BadRequestError):
            raise
        logger.warning(
            "[llm] structured output 호출 실패, 일반 호출로 재시도: %s: %s",
            type(e).__name__,
            e,
        )
        return None, await llm.ainvoke(messages)
    parsed = result.get("parsed")
    return (parsed if isinstance(parsed, dict) else None), result.get("raw")
