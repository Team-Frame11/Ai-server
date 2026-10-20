from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from models.session import InterviewTurn
from schemas.interview import (
    FollowUpRequest,
    InterviewResponse,
)
from services.interview.session import (
    append_turn_to_session,
    check_session_owner,
    get_or_create_session,
    history_object,
)

logger = logging.getLogger(__name__)

LLM = create_llm(500)


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "Redis 세션에 저장된 role/message 대화 기록을 바탕으로 후속 질문 하나를 만든다."
    ),
    "rules": [
        "conversation.messages의 role/message 대화 기록을 근거로 이어서 묻는다.",
        "role이 'ai'인 발화는 우리가 던진 질문, 'user'인 발화는 지원자의 답변이다.",
        "role이 'none'인 발화는 아직 답변을 기다리는 질문이다.",
        "이미 충분히 확인된 내용을 반복해서 묻지 않는다.",
        "항상 한국어로 답변한다.",
        "질문은 딱 1개만 생성한다.",
        "적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).",
        "입양 적합성 판단에 필요한 정보(주거 공간/주소/직장/부재 시간/동거인 유무/"
        "반려동물 유무·수/알레르기/자녀 유무/반려 경험, 그리고 지원자의 성향이나 "
        "양육 태도)가 아직 부족하면 그 부분을 우선적으로 묻는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "아래 키만 가진 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
        "example": {"empathy": "공감 한마디", "question": "질문 문장"},
        "keys": {
            "empathy": "직전 답변에 대한 짧은 공감 (1문장)",
            "question": "지원자에게 던질 후속 질문 (1개)",
        },
    },
})

# LLM을 쓸 수 없을 때 대신 던지는 기본 후속 질문
FALLBACK_QUESTION = (
    "말씀 잘 들었습니다.\n"
    "그럼 반려동물을 맞이한 뒤 하루 중 돌봄에 쓸 수 있는 시간은 "
    "어느 정도인지 조금 더 구체적으로 여쭤봐도 될까요?"
)


def _input_object(payload: FollowUpRequest, session) -> Dict[str, Any]:
    # LLM 입력: Redis 세션 이력을 role/message JSON 객체로 + 직전 질문에 대한 새 답변
    input_obj: Dict[str, Any] = history_object(session.history)
    input_obj["latestAnswer"] = payload.current_answer or "답변 없음"
    return input_obj


# 공감 + 질문 메세지를 한 문단으로 결합
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    empathy = str(data.get("empathy") or "").strip()
    question = str(data.get("question") or "").strip()
    if question:
        return f"{empathy}\n{question}" if empathy else question
    return raw_text.strip()


# 후속 질문 생성: Redis 세션(session_id)의 질문/답변 이력을 프롬프트에 넣어 생성
async def generate_follow_up_question(payload: FollowUpRequest) -> InterviewResponse:
    session, created = await get_or_create_session(
        payload.session_id,
        payload.applicant_id,
    )
    check_session_owner(session, payload.applicant_id)
    if payload.applicant_id and not session.applicant_id:
        session.applicant_id = payload.applicant_id
    # session_id만 온 요청도 응답에는 실제 세션 소유자를 채워 준다.
    applicant_id = session.applicant_id or payload.applicant_id or "unknown"
    used_fallback = created and payload.session_id is not None

    # Redis 세션이 만료됐으면 프론트가 보내준 이전 기록으로 복구한다.
    if used_fallback and payload.previous_turns:
        session.history = list(payload.previous_turns)

    # 직전 질문(마지막 턴)에 이번 요청의 답변을 채운다.
    if payload.current_answer and session.history:
        last_turn = session.history[-1]
        if not last_turn.answer:
            last_turn.answer = payload.current_answer

    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(_input_object(payload, session))),
        ]
        response = await LLM.ainvoke(messages)
        raw_text = response.content
        try:
            data = extract_json(raw_text)
            message = _render_message(data, raw_text)
        except Exception:
            message = (raw_text or "").strip() or FALLBACK_QUESTION
    except Exception as e:
        # LLM 서버 미기동/응답 오류 시에도 면접이 이어지도록 기본 후속 질문을 씀
        logger.warning(
            "[follow_up] LLM 질문 생성 실패, fallback 질문 사용: %s: %s",
            type(e).__name__, e,
        )
        message = FALLBACK_QUESTION

    logger.info("[follow_up] %s", message)

    turn = InterviewTurn(question=message)
    session = await append_turn_to_session(session, turn)

    return InterviewResponse(
        applicant_id=applicant_id,
        message=message,
        session_id=session.session_id,
        notes=(
            "Redis 세션이 만료되어 프론트가 보내준 기록으로 이어서 질문합니다."
            if used_fallback
            else "후속 질문 생성 완료. Redis 세션의 최신 이력을 반영했습니다."
        ),
        previous_turn_summary=None,
        turn_index=len(session.history),
    )


# 직접 이력을 넘겨 후속 질문을 만듬
async def follow_up_from_history(
    applicant_id: str,
    previous_turns: list,
    session_id: str | None = None,
    current_answer: str | None = None,
) -> InterviewResponse:
    return await generate_follow_up_question(
        FollowUpRequest(
            applicant_id=applicant_id,
            session_id=session_id or "",
            current_answer=current_answer or "",
            previous_turns=previous_turns,
        )
    )
