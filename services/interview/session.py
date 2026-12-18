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


# 후속 질문 생성용 면접 기억.
#  - 질문 원문은 전부 남긴다(같은 질문을 반복하지 않기 위해).
#  - 답변은 마지막 턴만 길게, 이전 턴은 미리보기 길이로 자른다.
#  - 최종 판정은 history_object로 전문을 쓰므로 여기서는 압축만 한다.
ANSWER_PREVIEW_CHARS = 400
LATEST_ANSWER_CHARS = 600
MEMORY_MAX_TURNS = 12


def interview_memory(history: List[InterviewTurn]) -> Dict[str, Any]:
    turns = history[-MEMORY_MAX_TURNS:]
    questions: List[str] = []
    answers: List[Optional[str]] = []
    covered: List[str] = []

    for index, turn in enumerate(turns):
        questions.append(turn.question)
        text = (turn.answer or "").strip()
        limit = (
            LATEST_ANSWER_CHARS
            if index == len(turns) - 1
            else ANSWER_PREVIEW_CHARS
        )
        answers.append(text[:limit] if text else None)
        if turn.area and turn.area not in covered:
            covered.append(turn.area)

    return {
        "interview": {
            "questions": questions,
            "answers": answers,
            "coveredAreas": covered,
        }
    }


# LLM 프롬프트를 위한 JSON 객체: role/message 형태의 대화 기록
#  - role: "ai"(질문) / "user"(답변) / "none"(아직 답변 없음)
def history_object(history: List[InterviewTurn], max_turns: int = 12) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []
    for turn in history[-max_turns * 2:]:
        messages.append({"role": "ai", "message": turn.question})
        if turn.answer:
            message: Dict[str, Any] = {"role": "user", "message": turn.answer}
            if turn.flag:
                message["flag"] = turn.flag
            messages.append(message)
        else:
            messages.append({"role": "none", "message": "(아직 답변 없음)"})
    return {
        "conversation": {
            "messages": messages,
            "turnCount": len(history),
            "note": (
                "role이 'none'인 발화는 아직 답변을 기다리는 질문이다. "
                "flag는 답변에서 감지된 주의 유형(animal_harm/threat/self_harm)이다."
            ),
        }
    }
