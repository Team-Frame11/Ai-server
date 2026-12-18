from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import ainvoke_structured, create_llm, json_schema
from services.llm.json_utils import (
    extract_json,
    json_text,
    looks_like_json,
    loose_json_fields,
    response_text,
    text_field,
)
from services.llm.usage import log_usage
from models.session import InterviewSession, InterviewTurn
from schemas.interview import (
    ApplicantProfile,
    FirstQuestionRequest,
)
from schemas.interview_flow import (
    TOTAL_INTERVIEW_QUESTIONS,
    InterviewFlowResponse,
)
from services.llm.context import (
    personality_from_answers,
    preference_object,
    profile_must_check,
    profile_object,
    scored_assessment_object,
    survey_object,
)
from services.interview.flow import (
    OPTIONAL_INTERVIEW_AREAS,
    REQUIRED_INTERVIEW_AREAS,
    InterviewCompletedError,
    asked_count,
    is_interview_complete,
    pending_turn,
    question_response,
    resolve_interview_session,
)
from services.interview.session import (
    append_turn_to_session,
    save_session,
)

logger = logging.getLogger(__name__)

LLM = create_llm(500)


# 시스템 프롬프트 -> json 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기동물 입양 상담 전문가",
    "task": (
        "Redis에 저장된 설문 답안(NEO/ANGER/PCLR/PREF)과 지원자 프로필을 읽고, "
        "입양 적합성 판단에 도움이 될 첫 번째 질문 하나를 만든다. "
        f"면접은 총 {TOTAL_INTERVIEW_QUESTIONS}개의 짧은 질문으로 진행한다."
    ),
    "rules": [
        "첫 질문이므로 지원자의 면접 답변은 존재하지 않는다. 어떤 답변도 근거로 쓰지 않는다.",
        "설문 답안(성격검사 NEO/ANGER/PCLR, 선호도 PREF)과 프로필(주거 공간/주소/"
        "직장/부재 시간/동거인 유무/반려동물 유무·수/알레르기 유무/자녀 유무/반려 경험)만"
        "근거로 판단한다.",
        "근거 없는 내용을 추측하지 않는다.",
        "항상 한국어로 답변한다.",
        "survey는 설문 답변을 문장으로 바꾼 사실이다. 이미 답한 내용은 다시 묻지 말고 "
        "그 내용을 근거로 구체적으로 확인한다.",
        "회원정보 프로필과 선호(PREF)가 어긋나면 실제 상황을 확인하는 질문을 한다. "
        "예: 주거 형태가 '아파트'인데 선호 공간이 '좁은 실내 공간(원룸)'이면 실제 주거 형태를 묻는다.",
        "설문 점수나 문항 원문을 그대로 읽어 주지 않는다.",
        "지원자가 원하는 동물이 개인지 고양이인지 아직 모르므로, 개·고양이를 단정하지 않고 "
        "'반려동물'로 묻는다.",
        "질문은 딱 1개만 만들고, 공감이나 인사말 없이 질문 문장만 출력한다.",
        "질문은 한 문장, 25~40자 내외로 짧게 만든다. 한 질문에서 한 가지만 묻는다.",
        f"면접은 {TOTAL_INTERVIEW_QUESTIONS}개 질문으로 진행하며, 필수 영역"
        f"({', '.join(REQUIRED_INTERVIEW_AREAS)})을 먼저 모두 다루고 남은 질문으로 "
        f"보조 영역({', '.join(OPTIONAL_INTERVIEW_AREAS)})을 확인한다.",
        "mustCheck(프로필의 위험 신호)가 있으면 그중 가장 중요한 것을 관련 필수 영역과 함께 묻는다. "
        "없으면 필수 영역 중 하나를 골라 짧게 묻는다.",
        "성격검사 결과와 알고리즘 채점 결과(scoredAssessment)는 질문 방향을 잡는 데만 "
        "활용하고, 점수를 그대로 인용하거나 판단 문구를 만들어내지는 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "아래 키만 가진 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
        "example": {"question": "하루 중 돌봄에 쓸 수 있는 시간은 얼마나 되나요?"},
        "keys": {
            "question": "지원자에게 던질 첫 질문 (한 문장, 1개)",
        },
    },
})

# 면접 시작 인사. 첫 질문 앞에만 붙이고, 세션에도 함께 저장한다.
FIRST_GREETING = (
    "안녕하세요! AI 면접에 참여해 주셔서 감사합니다. "
    "설문조사에 끝까지 정성껏 응답해 주신 덕분에 준비가 잘 되었습니다. "
    "편안한 마음으로 아래 질문부터 차근차근 답변해 주세요."
)

# LLM을 쓸 수 없을 때 대신 던지는 기본 첫 질문
FALLBACK_QUESTION = "하루 중 반려동물과 지낼 수 있는 시간은 얼마나 되나요?"

OUTPUT_SCHEMA = json_schema("first_question", "면접 첫 질문", {
    "question": {"type": "string"},
})


# 첫 질문 생성 컨텍스트: 답변 없이 설문 답안 + 프로필 정보만 사용
# payload에 답안이 없으면 같은 assessment_id에 저장된 설문 답안/프로필을 사용한다.
def _input_object(
    payload: FirstQuestionRequest,
    session: InterviewSession,
) -> Dict[str, Any]:
    answers = payload.answers or session.assessment.raw_answers

    profile = payload.profile
    if profile is None and session.assessment.profile:
        profile = ApplicantProfile(**session.assessment.profile)

    personality = personality_from_answers(answers)

    input_obj: Dict[str, Any] = {
        "profile": profile_object(profile)["profile"],
    }
    # 설문 답변 숫자를 문항 원문 + 답변 뜻으로 풀어서 근거로 쓸 수 있게 한다.
    input_obj.update(
        survey_object(answers, session.assessment.preference, profile)
    )
    if personality is not None:
        input_obj["personality"] = personality

    scored = scored_assessment_object(
        session.assessment.neo,
        session.assessment.anger,
        session.assessment.pclr,
        session.assessment.preference,
    )
    if scored is not None:
        input_obj["scoredAssessment"] = scored

    preference = preference_object(session.assessment.preference)
    if preference:
        input_obj["preference"] = preference["preference"]

    must_check = profile_must_check(profile)
    if must_check:
        input_obj["mustCheck"] = must_check

    return input_obj


# 질문 메세지만 반환한다 (공감 문장은 붙이지 않는다).
# JSON 조각이 사용자 화면에 그대로 나가지 않도록, 질문을 못 찾으면 기본 질문을 쓴다.
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    question = text_field(data, "question")
    if question:
        return question
    text = raw_text.strip()
    if text and not looks_like_json(text):
        return text
    logger.warning("[first_question] LLM 응답에서 질문을 찾지 못해 기본 질문 사용: %s", text[:300])
    return FALLBACK_QUESTION


# 첫 질문 생성 (assessment_id로 설문/프로필 조회 + 질문 저장)
async def generate_first_question(
    payload: FirstQuestionRequest,
) -> InterviewFlowResponse:
    session = await resolve_interview_session(
        assessment_id=payload.assessment_id,
    )

    # 첫 질문 요청에 설문 답안/프로필이 함께 오면 세션에도 남긴다.
    # (검사 제출 API를 거치지 않아도 이후 follow-up/최종 피드백이 같은 세션 데이터를 본다.)
    if payload.answers:
        merged = dict(session.assessment.raw_answers)
        merged.update(payload.answers)
        session.assessment.raw_answers = merged
    if payload.profile is not None:
        session.assessment.profile = payload.profile.model_dump()

    # 같은 세션에서 first를 재호출해도 질문이 중복 생성되지 않게 한다.
    if session.history:
        # 9문항이 모두 끝났으면 질문 대신 최종 결과를 안내한다.
        if is_interview_complete(session) and pending_turn(session) is None:
            raise InterviewCompletedError(
                "면접이 이미 끝났습니다. 최종 결과는 POST /api/ai/interview/result로 "
                "조회하세요."
            )

        pending = pending_turn(session) or session.history[-1]
        await save_session(session)
        # 같은 문장의 질문이 여러 번 있어도 위치가 틀리지 않도록 객체 동일성으로 찾는다.
        position = next(
            index
            for index, turn in enumerate(session.history)
            if turn is pending
        )
        return question_response(session, pending.question, position + 1)

    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(_input_object(payload, session))),
        ]
        data, response = await ainvoke_structured(LLM, messages, OUTPUT_SCHEMA)
        log_usage("interview.first_question", response)
        raw_text = response_text(response)
        if data is None:
            try:
                data = extract_json(raw_text)
            except ValueError:
                # 잘리거나 따옴표가 깨진 JSON이면 읽히는 필드만 건진다.
                logger.warning("[first_question] LLM 응답 JSON 파싱 실패, 필드만 추출: %s", raw_text[:300])
                data = loose_json_fields(raw_text)
        message = _render_message(data, raw_text)
    except Exception as e:
        # LLM 서버 미기동/응답 오류 시에도 면접을 시작할 수 있게 fallback 질문을 씀
        logger.warning(
            "[first_question] LLM 질문 생성 실패, fallback 질문 사용: %s: %s",
            type(e).__name__, e,
        )
        message = FALLBACK_QUESTION

    # 면접 시작 인사 + 첫 질문. 세션에도 같은 문장을 남겨 재호출 시에도 동일하게 내려준다.
    message = f"{FIRST_GREETING}\n\n{message}"

    logger.info("[first_question] %s", message)

    turn = InterviewTurn(question=message, answer=None)
    session = await append_turn_to_session(session, turn)

    return question_response(session, message, asked_count(session))
