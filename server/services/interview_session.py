from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from server.core.redis import redis_client
from server.schemas.session import InterviewSession, InterviewTurn

logger = logging.getLogger(__name__)

# Redis 세션 형태
SESSION_KEY_PREFIX = "session:"

# TTL 관리
SESSION_TTL_SECONDS = 3600


# session_id -> Redis 키 변환
def _key(session_id: str) -> str:
    return f"{SESSION_KEY_PREFIX}{session_id}"


# 세션을 Redis에 저장 (JSON 직렬화 + TTL). 새 세션 생성 / 기록 갱신 모두 여기로 옴
async def save_session(session: InterviewSession, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
    try:
        await redis_client.setex(_key(session.session_id), ttl_seconds, session.model_dump_json())
    except Exception as e:
        logger.warning("[interview_session] 세션 저장 실패(Redis 미가동?): %s: %s", type(e).__name__, e)


# session_id로 세션을 Redis에서 꺼냄. 없거나 Redis 장애면 None.
async def get_session(session_id: str) -> Optional[InterviewSession]:
    try:
        session_json = await redis_client.get(_key(session_id))
    except Exception as e:
        logger.warning("[interview_session] 세션 조회 실패(Redis 미가동?): %s: %s", type(e).__name__, e)
        return None
    if not session_json:
        return None
    return InterviewSession.model_validate_json(session_json)


# 세션이 없으면 새로 만듬 / 반환
async def get_or_create_session(session_id: Optional[str] = None) -> tuple[InterviewSession, bool]:
    if session_id:
        existing = await get_session(session_id)
        if existing is not None:
            return existing, False
    return InterviewSession(), True

# 질문/답변 1턴 추가 -> Redis 저장
async def append_turn_to_session(session: InterviewSession, turn: InterviewTurn) -> InterviewSession:
    session.history.append(turn)
    await save_session(session)
    return session

# LLM 프롬프트를 위한 JSON 객체
def history_object(history: List[InterviewTurn], max_turns: int = 12) -> Dict[str, Any]:
    turns: List[Dict[str, Any]] = []
    for i, turn in enumerate(history[-max_turns:], start=1):
        turns.append({
            "turn": i,
            "question": turn.question,
            "answer": turn.answer or "답변 없음",
        })
    return {
        "history": {
            "turns": turns,
            "turnCount": len(history),
            "note": "답변이 '답변 없음'인 턴은 아직 답변을 기다리는 질문이다.",
        }
    }


# [Q1]/[A1] 형태의 텍스트 요약이 필요할 때 사용
def summary_from_history(history: List[InterviewTurn], max_turns: int = 12) -> str:
    if not history:
        return "아직 이전 질문이 없습니다."

    lines: List[str] = []
    for i, turn in enumerate(history[-max_turns:], start=1):
        question = turn.question
        answer = turn.answer or "답변 없음"
        lines.append(f"[Q{i}] {question}\n[A{i}] {answer}")
    return "\n\n".join(lines)


# 세션 삭제
async def clear_session(session_id: str) -> None:
    try:
        await redis_client.delete(_key(session_id))
    except Exception as e:
        logger.warning("[interview_session] 세션 삭제 실패(Redis 미가동?): %s: %s", type(e).__name__, e)


# 세션 상태 요약
async def session_info(session_id: str) -> Dict[str, Any]:
    session = await get_session(session_id)
    if session is None:
        return {
            "session_id": session_id,
            "exists": False,
            "turn_count": 0,
            "recent_turns": [],
        }

    return {
        "session_id": session.session_id,
        "exists": True,
        "turn_count": len(session.history),
        "recent_turns": session.history[-6:],  # 확인용으로 최근 6턴만 담는다
    }