from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.session import InterviewSession, InterviewTurn
from repositories import session_repository
from schemas.session import (
    ConversationMessage,
    SessionSaveRequest,
    SessionSaveResponse,
)

# 실제 저장/조회는 repositories/session_repository에 있음.


# 세션을 저장
async def save_session(session: InterviewSession, ttl_seconds: int = session_repository.SESSION_TTL_SECONDS) -> None:
    await session_repository.save_session(session, ttl_seconds)


# session_id로 세션을 가져옴. 없으면 None.
async def get_session(session_id: str) -> Optional[InterviewSession]:
    return await session_repository.find_session(session_id)


# 세션이 없으면 새로 만듬 / 반환
async def get_or_create_session(session_id: Optional[str] = None) -> tuple[InterviewSession, bool]:
    if session_id:
        existing = await get_session(session_id)
        if existing is not None:
            return existing, False
    return InterviewSession(), True


# 세션을 무조건 가져옴. 없으면 None을 반환
async def require_session(session_id: str) -> Optional[InterviewSession]:
    return await get_session(session_id)


# role/message 대화 목록을 질문/답변 턴으로 묶는다.
def turns_from_messages(messages: List[ConversationMessage]) -> List[InterviewTurn]:
    turns: List[InterviewTurn] = []
    for msg in messages:
        text = (msg.message or "").strip()
        if not text:
            continue
        if msg.role == "ai":
            turns.append(InterviewTurn(question=text))
        elif msg.role == "user" and turns:
            last = turns[-1]
            if last.answer is None:
                last.answer = text
    return turns


# 저장 전용 API 본체: JSON 요청 -> 세션 조회/생성 -> role/message 턴 변환 -> append 저장
async def save_messages_to_session(payload: SessionSaveRequest) -> SessionSaveResponse:
    session, created = await get_or_create_session(payload.session_id)

    # 기존 세션의 마지막 미답변 질문에 user 답변을 먼저 채운다 (질문-답변 유실 방지)
    if session.history and not created:
        first_user = next((m for m in payload.messages if m.role == "user"), None)
        last_turn = session.history[-1]
        if first_user and first_user.message and last_turn.answer is None:
            last_turn.answer = first_user.message
            payload = payload.model_copy(
                update={"messages": [m for m in payload.messages if m is not first_user]}
            )

    new_turns = turns_from_messages(payload.messages)
    session.history.extend(new_turns)
    await save_session(session)

    return SessionSaveResponse(
        session_id=session.session_id,
        turn_count=len(session.history),
        saved_message_count=len(payload.messages),
        notes=(
            "새 세션을 생성하고 저장했습니다."
            if created
            else "기존 세션에 대화를 추가 저장했습니다."
        ),
    )


# 질문/답변 1턴 추가 -> 저장
async def append_turn_to_session(session: InterviewSession, turn: InterviewTurn) -> InterviewSession:
    session.history.append(turn)
    await save_session(session)
    return session


# LLM 프롬프트를 위한 JSON 객체: role/message 형태의 대화 기록
#  - role: "ai"(질문) / "user"(답변) / "none"(아직 답변 없음)
def history_object(history: List[InterviewTurn], max_turns: int = 12) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []
    for turn in history[-max_turns * 2:]:
        messages.append({"role": "ai", "message": turn.question})
        if turn.answer:
            messages.append({"role": "user", "message": turn.answer})
        else:
            messages.append({"role": "none", "message": "(아직 답변 없음)"})
    return {
        "conversation": {
            "messages": messages,
            "turnCount": len(history),
            "note": "role이 'none'인 발화는 아직 답변을 기다리는 질문이다.",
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
    await session_repository.delete_session(session_id)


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
