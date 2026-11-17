from __future__ import annotations

import asyncio
import os

import redis.asyncio as redis

import config  # noqa: F401  # 모듈 import 전에 .env 적용

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
# lifespan 헬스체크가 Jackie될 때 전체 테스트/서버 시작이 느려지지 않게 짧게 대기
REDIS_PING_TIMEOUT = float(os.getenv("REDIS_PING_TIMEOUT", "1.0"))

redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    db=REDIS_DB,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)

# Redis 연동 여부 확인
async def check_redis_connection() -> bool:
    try:
        await asyncio.wait_for(redis_client.ping(), timeout=REDIS_PING_TIMEOUT)
        return True
    except Exception:
        return False