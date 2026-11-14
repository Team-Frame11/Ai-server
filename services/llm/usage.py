from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# LLM 호출 1건의 토큰 사용량을 로그로 남긴다.
# before/after 비교는 이 로그의 input_tokens/output_tokens 합계로 한다.
# (mock LLM처럼 usage_metadata가 없는 응답은 None으로 남고 예외를 내지 않는다)
def log_usage(tag: str, response: Any) -> None:
    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")

    if input_tokens is None:
        metadata = getattr(response, "response_metadata", None) or {}
        token_usage = metadata.get("token_usage") or {}
        input_tokens = token_usage.get("prompt_tokens")
        output_tokens = token_usage.get("completion_tokens")

    logger.info(
        "[llm_usage] %s input_tokens=%s output_tokens=%s",
        tag,
        input_tokens,
        output_tokens,
    )
