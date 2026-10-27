from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

from models.session import InterviewSession
from repositories.redis_client import redis_client

REDIS_OP_TIMEOUT = float(os.getenv("REDIS_OP_TIMEOUT", "1.5"))

logger = logging.getLogger(__name__)

# Redis 키 형태: assessment:{assessment_id}
# 설문/면접/최종 결과가 전부 이 키 하나에 저장된다.
ASSESSMENT_KEY_PREFIX = "assessment:"

# 검사지 + AI 면접을 한 키에서 운용하므로 검사 결과 TTL과 맞춘다.
ASSESSMENT_TTL_SECONDS = int(os.getenv("ASSESSMENT_TTL_SECONDS", str(24 * 3600)))


# assessment_id -> Redis 키 변환
def _key(assessment_id: str) -> str:
    return f"{ASSESSMENT_KEY_PREFIX}{assessment_id}"


async def _setex(key: str, value: str, ttl_seconds: int) -> None:
    await asyncio.wait_for(
        redis_client.setex(key, ttl_seconds, value),
        timeout=REDIS_OP_TIMEOUT,
    )


async def _get(key: str) -> Optional[str]:
    return await asyncio.wait_for(redis_client.get(key), timeout=REDIS_OP_TIMEOUT)


async def _delete(key: str) -> None:
    await asyncio.wait_for(redis_client.delete(key), timeout=REDIS_OP_TIMEOUT)


# 검사 번들을 Redis에 저장 (JSON 직렬화 + TTL)
async def save(
    session: InterviewSession,
    ttl_seconds: int = ASSESSMENT_TTL_SECONDS,
) -> None:
    try:
        await _setex(_key(session.assessment_id), session.model_dump_json(), ttl_seconds)
    except Exception as e:
        logger.warning(
            "[assessment_repository] 저장 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )


# assessment_id로 검사 번들을 꺼냄. 없거나 Redis 장애면 None.
async def find(assessment_id: str) -> Optional[InterviewSession]:
    try:
        payload = await _get(_key(assessment_id))
    except Exception as e:
        logger.warning(
            "[assessment_repository] 조회 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return None
    if not payload:
        return None
    try:
        return InterviewSession.model_validate_json(payload)
    except Exception as e:
        logger.warning(
            "[assessment_repository] 역직렬화 실패: %s: %s",
            type(e).__name__,
            e,
        )
        return None


# 검사 번들 삭제
async def delete(assessment_id: str) -> None:
    try:
        await _delete(_key(assessment_id))
    except Exception as e:
        logger.warning(
            "[assessment_repository] 삭제 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
