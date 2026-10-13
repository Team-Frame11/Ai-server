from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from models.session import InterviewTurn
from schemas.interview import (
    FirstQuestionRequest,
    InterviewResponse,
)
from services.llm.context import personality_object, profile_object
from services.interview.session import (
    append_turn_to_session,
    get_or_create_session,
)
from services.assessment.questionnaire import (
    order_items,
    validate_answer_value,
)

logger = logging.getLogger(__name__)

LLM = create_llm(500)


# 시스템 프롬프트 -> json 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "지원자 정보의 첫 인상을 파악하고, 입양 적합성 판단에 도움이 될 "
        "첫 번째 질문 하나를 만든다."
    ),
    "rules": [
        "첫 질문이므로 지원자의 답변은 존재하지 않는다. 어떤 답변도 근거로 쓰지 않는다.",
        "질문지(성격검사 NEO/ANGER/PCLR 답안)와 프로필(주거 공간/주소/"
        "직장/부재 시간/동거인 유무/반려동물 유무·수/알레르기 유무/자녀 유무/반려 경험)만"
        "근거로 판단한다.",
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

# LLM을 쓸 수 없을 때 대신 던지는 기본 첫 질문
FALLBACK_QUESTION = (
    "입양을 결심하셨다니 정말 기쁜 일이에요.\n"
    "먼저, 반려동물과 함께 지내게 되면 하루 일과가 어떻게 달라질지 "
    "지금 생각하고 계신 부분이 있으실까요?"
)


# 3가지 검사(NEO/ANGER/PCLR) 답안 객체를 문항 순서대로 정렬+검증해 점수 리스트로 변환
def _ordered_scores(answers: Dict[str, Any], test: str) -> list[int] | None:
    raw = answers.get(test)
    if not isinstance(raw, dict) or not raw:
        return None
    # 내부 상수(ORDER/SCALE/QUESTIONS)는 대문자 키("NEO" 등)라서 정규화한다
    test = test.upper()
    scores: list[int] = []
    for key in order_items(test):
        if key not in raw:
            raise ValueError(f"{test} 검사의 누락된 문항: {key}")
        scores.append(validate_answer_value(int(raw[key]), test))
    return scores


# 첫 질문 생성 컨텍스트: 답변 없이 검사 답안(NEO/ANGER/PCLR) + 프로필 정보만 사용
def _input_object(payload: FirstQuestionRequest) -> Dict[str, Any]:
    from schemas.interview import PersonalityTestResult

    personality: Dict[str, Any] | None = None
    neo = _ordered_scores(payload.answers, "neo")
    anger = _ordered_scores(payload.answers, "anger")
    pclr = _ordered_scores(payload.answers, "pclr")
    if neo or anger or pclr:
        personality = personality_object(
            PersonalityTestResult(neo=neo, anger=anger, pclr=pclr)
        )["personality"]

    input_obj: Dict[str, Any] = {
        "profile": profile_object(payload.profile)["profile"],
    }
    if personality is not None:
        input_obj["personality"] = personality
    return input_obj


# 공감 + 질문 메세지를 한 문단으로 결합
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    empathy = str(data.get("empathy") or "").strip()
    question = str(data.get("question") or "").strip()
    if question:
        return f"{empathy}\n{question}" if empathy else question

    return raw_text.strip()


def _fallback_message(raw_text: str) -> str:
    text = (raw_text or "").strip()
    return text or FALLBACK_QUESTION


# 첫 질문 생성 (Redis 세션 생성 + 질문 저장)
async def generate_first_question(payload: FirstQuestionRequest) -> InterviewResponse:
    # 첫 질문이므로 항상 새 세션을 만든다 (기존 세션 재사용 금지)
    session, created = await get_or_create_session(session_id=None)

    try:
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
    except Exception as e:
        # LLM 서버 미기동/응답 오류 시에도 면접을 시작할 수 있게 fallback 질문을 씀
        logger.warning(
            "[first_question] LLM 질문 생성 실패, fallback 질문 사용: %s: %s",
            type(e).__name__, e,
        )
        message = FALLBACK_QUESTION

    logger.info("[first_question] %s", message)

    turn = InterviewTurn(question=message, answer=None)
    session = await append_turn_to_session(session, turn)

    return InterviewResponse(
        applicant_id=payload.applicant_id,
        message=message,
        session_id=session.session_id,
        notes="첫 질문 생성 완료. 이후 follow-up 요청 때 이 session_id를 함께 보내세요.",
        turn_index=len(session.history),
    )