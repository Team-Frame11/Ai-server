from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

from models.session import InterviewSession
from repositories.redis_client import redis_client

REDIS_OP_TIMEOUT = float(os.getenv("REDIS_OP_TIMEOUT", "1.5"))

logger = logging.getLogger(__name__)

# Redis 세션 키 형태
SESSION_KEY_PREFIX = "session:"

# TTL 관리
SESSION_TTL_SECONDS = 3600


# session_id -> Redis 키 변환
def _key(session_id: str) -> str:
    return f"{SESSION_KEY_PREFIX}{session_id}"


# 세션을 Redis에 저장 (JSON 직렬화 + TTL)
async def save_session(session: InterviewSession, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
    try:
        await asyncio.wait_for(
            redis_client.setex(_key(session.session_id), ttl_seconds, session.model_dump_json()),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[session_repository] 세션 저장 실패(Redis 미가동?): %s: %s", type(e).__name__, e)


# session_id로 세션을 Redis에서 꺼냄. 없거나 Redis 장애면 None.
async def find_session(session_id: str) -> Optional[InterviewSession]:
    try:
        session_json = await asyncio.wait_for(
            redis_client.get(_key(session_id)),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[session_repository] 세션 조회 실패(Redis 미가동?): %s: %s", type(e).__name__, e)
        return None
    if not session_json:
        return None
    return InterviewSession.model_validate_json(session_json)


# 세션 삭제
async def delete_session(session_id: str) -> None:
    try:
        await asyncio.wait_for(
            redis_client.delete(_key(session_id)),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[session_repository] 세션 삭제 실패(Redis 미가동?): %s: %s", type(e).__name__, e)
