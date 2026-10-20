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

# applicant_id -> 현재 진행 중인 session_id 인덱스.
# 일반 백엔드가 session_id를 저장하지 않아도 applicant_id로 세션을 찾을 수 있게 한다.
APPLICANT_SESSION_KEY_PREFIX = "applicant:"

# 검사지 + AI 면접을 한 세션에서 운용하므로 검사 결과 TTL(24시간)과 맞춘다.
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(24 * 3600)))


# session_id -> Redis 키 변환
def _key(session_id: str) -> str:
    return f"{SESSION_KEY_PREFIX}{session_id}"


def _applicant_key(applicant_id: str) -> str:
    return f"{APPLICANT_SESSION_KEY_PREFIX}{applicant_id}:active_session"


def _valid_applicant_id(applicant_id: Optional[str]) -> bool:
    return bool(applicant_id and applicant_id.strip() and applicant_id != "unknown")


async def _setex(key: str, value: str, ttl_seconds: int) -> None:
    await asyncio.wait_for(
        redis_client.setex(key, ttl_seconds, value),
        timeout=REDIS_OP_TIMEOUT,
    )


async def _get(key: str) -> Optional[str]:
    return await asyncio.wait_for(redis_client.get(key), timeout=REDIS_OP_TIMEOUT)


async def _delete(key: str) -> None:
    await asyncio.wait_for(redis_client.delete(key), timeout=REDIS_OP_TIMEOUT)


async def _set(key: str, value: str, ttl_seconds: int, nx: bool = False) -> bool:
    result = await asyncio.wait_for(
        redis_client.set(key, value, ex=ttl_seconds, nx=nx),
        timeout=REDIS_OP_TIMEOUT,
    )
    return bool(result)


# applicant_id의 현재 세션 인덱스를 조회. 없거나 Redis 장애면 None.
async def find_active_session_id(applicant_id: str) -> Optional[str]:
    if not _valid_applicant_id(applicant_id):
        return None
    try:
        return await _get(_applicant_key(applicant_id))
    except Exception as e:
        logger.warning(
            "[session_repository] 활성 세션 조회 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return None


# applicant_id -> session_id 인덱스를 원자적으로 선점한다.
# 동시에 같은 사용자가 최초 요청을 보내도 한 세션만 승리한다.
async def claim_active_session(
    applicant_id: str,
    session_id: str,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> bool:
    if not _valid_applicant_id(applicant_id):
        return False
    try:
        return await _set(
            _applicant_key(applicant_id), session_id, ttl_seconds, nx=True
        )
    except Exception as e:
        logger.warning(
            "[session_repository] 활성 세션 선점 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return False


# 현재 인덱스를 특정 세션으로 덮어쓴다. force_new에서만 사용한다.
async def set_active_session(
    applicant_id: str,
    session_id: str,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> None:
    if not _valid_applicant_id(applicant_id):
        return
    try:
        await _set(_applicant_key(applicant_id), session_id, ttl_seconds)
    except Exception as e:
        logger.warning(
            "[session_repository] 활성 세션 저장 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )


# 세션을 저장할 때 인덱스 TTL도 함께 갱신한다.
# 단, 이미 다른 세션이 인덱스를 차지하고 있으면 덮어쓰지 않는다.
async def touch_active_session(
    applicant_id: str,
    session_id: str,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> None:
    if not _valid_applicant_id(applicant_id):
        return
    try:
        current = await _get(_applicant_key(applicant_id))
        if current is None or current == session_id:
            await _set(_applicant_key(applicant_id), session_id, ttl_seconds)
    except Exception as e:
        logger.warning(
            "[session_repository] 활성 세션 갱신 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )


# 세션을 Redis에 저장 (JSON 직렬화 + TTL)
# sync_active=False는 새 세션을 만든 뒤 인덱스를 NX로 선점하기 전에 사용한다.
async def save_session(
    session: InterviewSession,
    ttl_seconds: int = SESSION_TTL_SECONDS,
    sync_active: bool = True,
) -> None:
    try:
        await _setex(_key(session.session_id), session.model_dump_json(), ttl_seconds)
    except Exception as e:
        logger.warning(
            "[session_repository] 세션 저장 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return

    if sync_active and session.applicant_id:
        await touch_active_session(session.applicant_id, session.session_id, ttl_seconds)


# session_id로 세션을 Redis에서 꺼냄. 없거나 Redis 장애면 None.
async def find_session(session_id: str) -> Optional[InterviewSession]:
    try:
        session_json = await _get(_key(session_id))
    except Exception as e:
        logger.warning(
            "[session_repository] 세션 조회 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return None
    if not session_json:
        return None
    try:
        return InterviewSession.model_validate_json(session_json)
    except Exception as e:
        logger.warning(
            "[session_repository] 세션 역직렬화 실패: %s: %s",
            type(e).__name__,
            e,
        )
        return None


# 세션 삭제. applicant_id 인덱스가 이 세션을 가리키면 함께 지운다.
async def delete_session(session_id: str) -> None:
    try:
        await _delete(_key(session_id))
    except Exception as e:
        logger.warning(
            "[session_repository] 세션 삭제 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
        return

    # 세션 JSON이 이미 지워졌으므로 applicant_id를 알 수 없다.
    # 호출자가 인덱스까지 정리해야 하는 경우 delete_active_session을 별도로 쓴다.
    return


async def delete_active_session(applicant_id: str, session_id: str) -> None:
    if not _valid_applicant_id(applicant_id):
        return
    try:
        current = await _get(_applicant_key(applicant_id))
        if current == session_id:
            await _delete(_applicant_key(applicant_id))
    except Exception as e:
        logger.warning(
            "[session_repository] 활성 세션 삭제 실패(Redis 미가동?): %s: %s",
            type(e).__name__,
            e,
        )
