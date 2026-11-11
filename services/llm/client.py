from __future__ import annotations

import os
from typing import Any

from langchain_openai import ChatOpenAI



# 프로젝트 루트의 .env 파일 경로
ENV_FILE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ".env",
)


def _load_env_file(path: str) -> None:
    # .env 파일을 직접 열어 읽고, KEY=VALUE 를 os.environ에 넣는다.
    # 이미 환경변수로 설정된 값은 덮어쓰지 않는다.
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

# 모듈 로드 시점에 .env 를 읽어 둔다 (LLM 호출 전에 항상 적용됨)
_load_env_file(ENV_FILE_PATH)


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