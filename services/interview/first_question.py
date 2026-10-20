from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from models.session import InterviewSession, InterviewTurn
from schemas.interview import (
    ApplicantProfile,
    FirstQuestionRequest,
    InterviewResponse,
)
from services.llm.context import personality_object, profile_object
from services.interview.session import (
    append_turn_to_session,
    check_session_owner,
    get_or_create_session,
    normalize_applicant_id,
    save_session,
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
# payload에 답안이 없으면 같은 session_id에 저장된 검사 답안/프로필을 사용한다.
def _input_object(
    payload: FirstQuestionRequest,
    session: InterviewSession | None = None,
) -> Dict[str, Any]:
    from schemas.interview import PersonalityTestResult

    answers = payload.answers
    if not answers and session is not None:
        answers = session.assessment.raw_answers

    profile = payload.profile
    if profile is None and session is not None and session.assessment.profile:
        profile = ApplicantProfile(**session.assessment.profile)

    personality: Dict[str, Any] | None = None
    neo = _ordered_scores(answers, "neo")
    anger = _ordered_scores(answers, "anger")
    pclr = _ordered_scores(answers, "pclr")
    if neo or anger or pclr:
        personality = personality_object(
            PersonalityTestResult(neo=neo, anger=anger, pclr=pclr)
        )["personality"]

    input_obj: Dict[str, Any] = {
        "profile": profile_object(profile)["profile"],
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


# 첫 질문 생성 (통합 세션 재사용/생성 + 질문 저장)
async def generate_first_question(payload: FirstQuestionRequest) -> InterviewResponse:
    # session_id가 있으면 그 통합 세션을 사용하고,
    # 없으면 applicant_id의 진행 중 세션을 재사용한다.
    session, created = await get_or_create_session(
        payload.session_id,
        payload.applicant_id,
    )
    check_session_owner(session, payload.applicant_id)
    if payload.applicant_id and not session.applicant_id:
        session.applicant_id = payload.applicant_id
    # session_id만 온 요청도 응답에는 실제 세션 소유자를 채워 준다.
    applicant_id = session.applicant_id or payload.applicant_id or "unknown"

    # 첫 질문 요청에 검사 답안/프로필이 함께 오면 세션에도 남긴다.
    # (검사 제출 API를 거치지 않아도 이후 follow-up/최종 피드백이 같은 세션 데이터를 본다.)
    if payload.answers:
        session.assessment.raw_answers = dict(payload.answers)
    if payload.profile is not None:
        session.assessment.profile = payload.profile.model_dump()

    # 같은 세션에서 first를 재호출해도 질문이 중복 생성되지 않게 한다.
    # 아직 답변을 기다리는 질문이 있으면 그 질문을 그대로 돌려준다.
    if session.history:
        pending = next(
            (turn for turn in reversed(session.history) if turn.answer is None),
            session.history[0],
        )
        await save_session(session)
        return InterviewResponse(
            applicant_id=applicant_id,
            message=pending.question,
            session_id=session.session_id,
            notes=(
                "이미 진행 중인 세션의 질문을 반환했습니다. "
                "다음 질문은 /questions/follow-up을 사용하세요."
            ),
            turn_index=len(session.history),
        )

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
        applicant_id=applicant_id,
        message=message,
        session_id=session.session_id,
        notes="첫 질문 생성 완료. 이후 follow-up 요청 때 이 session_id를 함께 보내세요.",
        turn_index=len(session.history),
    )