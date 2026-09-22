from __future__ import annotations

from typing import Any, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_output import extract_json, json_text
from server.services.interview_session import (
    append_turn_to_session,
    get_or_create_session,
    history_object,
)
from server.schemas.interview import (
    InterviewRequest,
    InterviewResponse,
    InterviewTurn,
)

# =====================================================================
# AI 면접 - 후속 질문 생성기
# =====================================================================
# 매 턴 Redis에서 최신 질문/답변 이력을 읽어 {history: ...} JSON 객체로 LLM에게 주고,
# 새 질문을 받아 다시 Redis에 저장한다. (이력이 계속 누적 갱신되는 핵심 파일)
# Redis 세션이 만료됐으면 프론트가 보내준 previous_turns로 대체(fallback)한다.
# =====================================================================

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=500,
)


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "이미 진행된 이전 질문/답변 기록을 바탕으로 후속 질문 하나를 만든다."
    ),
    "rules": [
        "이전 질문/답변 기록을 근거로 이어서 묻는다.",
        "이미 충분히 확인된 내용을 반복해서 묻지 않는다.",
        "항상 한국어로 답변한다.",
        "질문은 딱 1개만 생성한다.",
        "적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).",
        "입양 적합성 판단에 필요한 정보(주거 공간/위치/직장/부재 시간/동거인/"
        "반려동물/알레르기, 그리고 지원자의 성향이나 양육 태도)가 아직 부족하면 "
        "그 부분을 우선적으로 묻는다.",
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


def _input_object(payload: InterviewRequest, session) -> Dict[str, Any]:
    """LLM 입력: {history: {...}} + {latestAnswer: ...} 이름 붙은 JSON 객체."""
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


# 후속 질문 생성: Redis에 있는 값들을 갱신하면서 질문 생성
async def generate_follow_up_question(payload: InterviewRequest) -> InterviewResponse:
    session, created = await get_or_create_session(session_id=payload.session_id)
    used_fallback = created and payload.session_id is not None

    if used_fallback and payload.previous_turns:
        session.history = list(payload.previous_turns)

    if payload.current_answer and session.history:
        last_turn = session.history[-1]
        if not last_turn.answer:
            last_turn.answer = payload.current_answer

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
        message = raw_text.strip()
    print(message)

    turn = InterviewTurn(question=message)
    session = await append_turn_to_session(session, turn)

    return InterviewResponse(
        applicant_id=payload.applicant_id,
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
    current_answer: str | None = None,
) -> InterviewResponse:
    return await generate_follow_up_question(
        InterviewRequest(
            applicant_id=applicant_id,
            current_answer=current_answer,
            previous_turns=previous_turns,
        )
    )
