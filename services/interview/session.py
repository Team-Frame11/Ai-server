from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.session import InterviewSession, InterviewTurn
from repositories import assessment_repository

# 실제 저장/조회는 repositories/assessment_repository에 있음.


# assessment_id로 검사 번들을 가져옴. 없으면 None.
async def get_session(assessment_id: str) -> Optional[InterviewSession]:
    return await assessment_repository.find(assessment_id)


# 검사 번들 저장
async def save_session(
    session: InterviewSession,
    ttl_seconds: int = assessment_repository.ASSESSMENT_TTL_SECONDS,
) -> None:
    await assessment_repository.save(session, ttl_seconds)


# 질문/답변 1턴 추가 -> 저장
async def append_turn_to_session(
    session: InterviewSession,
    turn: InterviewTurn,
) -> InterviewSession:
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
