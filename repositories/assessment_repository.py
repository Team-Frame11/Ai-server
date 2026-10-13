from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

from models.assessment import AssessmentRecord
from repositories.redis_client import redis_client

REDIS_OP_TIMEOUT = float(os.getenv("REDIS_OP_TIMEOUT", "1.5"))

logger = logging.getLogger(__name__)

# Redis 키 형태
ASSESSMENT_KEY_PREFIX = "assessment:"

# 최종 피드백 요청이 검사 제출과 떨어져 있을 수 있어 면접 세션(1시간)보다 길게 잡음
ASSESSMENT_TTL_SECONDS = int(os.getenv("ASSESSMENT_TTL_SECONDS", str(24 * 3600)))


# assessment_id -> Redis 키 변환
def _key(assessment_id: str) -> str:
    return f"{ASSESSMENT_KEY_PREFIX}{assessment_id}"


# 검사 채점 결과를 Redis에 저장 (JSON 직렬화 + TTL)
async def save_assessment(
    record: AssessmentRecord,
    ttl_seconds: int = ASSESSMENT_TTL_SECONDS,
) -> None:
    try:
        await asyncio.wait_for(
            redis_client.setex(_key(record.assessment_id), ttl_seconds, record.model_dump_json()),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[assessment_repository] 검사 결과 저장 실패(Redis 미가동?): %s: %s", type(e).__name__, e)


# assessment_id로 검사 결과를 꺼냄. 없거나 Redis 장애면 None.
async def find_assessment(assessment_id: str) -> Optional[AssessmentRecord]:
    try:
        payload = await asyncio.wait_for(
            redis_client.get(_key(assessment_id)),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[assessment_repository] 검사 결과 조회 실패(Redis 미가동?): %s: %s", type(e).__name__, e)
        return None
    if not payload:
        return None
    return AssessmentRecord.model_validate_json(payload)


# 검사 결과 삭제
async def delete_assessment(assessment_id: str) -> None:
    try:
        await asyncio.wait_for(
            redis_client.delete(_key(assessment_id)),
            timeout=REDIS_OP_TIMEOUT,
        )
    except Exception as e:
        logger.warning("[assessment_repository] 검사 결과 삭제 실패(Redis 미가동?): %s: %s", type(e).__name__, e)
