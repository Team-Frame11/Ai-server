from __future__ import annotations

from typing import Any, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_output import extract_json, json_text
from server.services.context import personality_object, profile_object
from server.services.interview_session import (
    append_turn_to_session,
    get_or_create_session,
)
from server.schemas.interview import (
    InterviewRequest,
    InterviewResponse,
    InterviewTurn,
)

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=500,
)


# 시스템 프롬프트 -> json 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "지원자 정보의 첫 인상을 파악하고, 입양 적합성 판단에 도움이 될 "
        "첫 번째 질문 하나를 만든다."
    ),
    "rules": [
        "지원자의 정보(주거 공간/위치/직장/부재 시간/동거인/반려동물 유무/알레르기, "
        "그리고 성격검사 결과)를 근거로 판단한다.",
        "근거 없는 내용을 추측하지 않는다.",
        "항상 한국어로 답변한다.",
        "질문은 딱 1개만 생성한다.",
        "적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).",
        "첫 질문이므로 너무 한 번에 많은 것을 묻지 말고, 지원자 상황을 더 잘 "
        "이해하기 위한 핵심 질문 1개로 시작한다.",
        "성격검사 결과는 질문 방향을 잡는 데만 활용하고, 점수를 그대로 인용하거나 "
        "판단 문구를 만들어내지는 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "아래 키만 가진 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
        "example": {"empathy": "공감 한마디", "question": "질문 문장"},
        "keys": {
            "empathy": "지원자 상황에 대한 짧은 공감/인사 (1문장)",
            "question": "지원자에게 던질 첫 질문 (1개)",
        },
    },
})


def _input_object(payload: InterviewRequest) -> Dict[str, Any]:
    input_obj: Dict[str, Any] = {
        "profile": profile_object(payload.profile)["profile"],
        "personality": personality_object(payload.personality)["personality"],
    }
    if payload.current_answer:
        input_obj["currentAnswer"] = payload.current_answer
    return input_obj

# 공감 + 질문 메세지를 한 문단으로 결합
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    empathy = str(data.get("empathy") or "").strip()
    question = str(data.get("question") or "").strip()
    if question:
        return f"{empathy}\n{question}" if empathy else question

    return raw_text.strip()


def _fallback_message(raw_text: str) -> str:
    return raw_text.strip()


# 첫 질문 생성 (Redis 세션 생성 + 질문 저장)
async def generate_first_question(payload: InterviewRequest) -> InterviewResponse:
    session, created = await get_or_create_session(session_id=payload.session_id)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=json_text(_input_object(payload))),
    ]
    response = await LLM.ainvoke(messages)
    raw_text = response.content

    try:
        data = extract_json(raw_text)
        message = _render_message(data, raw_text)
    except Exception:
        message = _fallback_message(raw_text)
    print(message)

    turn = InterviewTurn(question=message, answer=payload.current_answer)
    session = await append_turn_to_session(session, turn)

    return InterviewResponse(
        applicant_id=payload.applicant_id,
        message=message,
        session_id=session.session_id,
        notes="첫 질문 생성 완료. 이후 follow-up 요청 때 이 session_id를 함께 보내세요.",
        turn_index=len(session.history),
    )