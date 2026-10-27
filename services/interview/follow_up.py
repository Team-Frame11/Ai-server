from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from models.session import InterviewTurn
from schemas.interview import (
    ApplicantProfile,
    FollowUpRequest,
)
from schemas.interview_flow import InterviewFlowResponse
from services.llm.context import (
    personality_from_answers,
    preference_object,
    profile_object,
)
from services.interview.flow import (
    InterviewCompletedError,
    is_interview_complete,
    question_response,
    resolve_interview_session,
)
from services.interview.session import (
    append_turn_to_session,
    history_object,
    save_session,
)

logger = logging.getLogger(__name__)

LLM = create_llm(500)


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "Redis에 저장된 설문 답안(NEO/ANGER/PCLR/PREF), 지원자 프로필, "
        "이전 AI 면접의 질문/답변을 모두 고려해 다음 후속 질문 하나를 만든다."
    ),
    "inputSections": {
        "profile": "주거 공간, 하루 부재 시간, 동거인/아이/현재 반려동물/알레르기/양육 경험.",
        "personality": "NEO/ANGER/PCLR 설문 원점수(문항 순서대로).",
        "preference": "PREF 6문항의 답변과 한국어 라벨 (선호 공간/크기/활동량/소음/애정/털).",
        "conversation": "지금까지의 AI 면접 질문/답변 기록. role이 'none'이면 답변 대기 중.",
        "latestAnswer": "직전 질문에 대한 지원자의 이번 답변.",
    },
    "rules": [
        "설문 답안, 프로필, 이전 질문/답변을 모두 근거로 이어서 묻는다.",
        "conversation.messages의 role이 'ai'인 발화는 우리가 던진 질문, 'user'인 발화는 지원자의 답변이다.",
        "이미 충분히 확인된 내용을 반복해서 묻지 않는다.",
        "성격검사 점수를 그대로 인용하거나 판단 문구를 만들지 않는다.",
        "항상 한국어로 답변한다.",
        "질문은 딱 1개만 생성한다.",
        "적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).",
        "입양 적합성 판단에 필요한 정보(주거 공간/주소/직장/부재 시간/동거인 유무/"
        "반려동물 유무·수/알레르기/자녀 유무/반려 경험, 그리고 지원자의 성향이나 "
        "양육 태도)가 아직 부족하면 그 부분을 우선적으로 묻는다.",
        "이번 질문이 면접의 마지막 질문일 수 있으므로, 남은 핵심 확인 사항을 정리하는 질문을 한다.",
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


# Redis 세션의 설문/프로필 + 면접 이력을 LLM 입력으로 만든다.
def _input_object(payload: FollowUpRequest, session) -> Dict[str, Any]:
    input_obj: Dict[str, Any] = history_object(session.history)

    profile = None
    if session.assessment.profile:
        profile = ApplicantProfile(**session.assessment.profile)
    input_obj["profile"] = profile_object(profile)["profile"]

    personality = personality_from_answers(session.assessment.raw_answers)
    if personality is not None:
        input_obj["personality"] = personality

    preference = preference_object(session.assessment.preference)
    if preference:
        input_obj["preference"] = preference["preference"]

    input_obj["latestAnswer"] = (payload.answer or "").strip() or "답변 없음"
    return input_obj


# 공감 + 질문 메세지를 한 문단으로 결합
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    empathy = str(data.get("empathy") or "").strip()
    question = str(data.get("question") or "").strip()
    if question:
        return f"{empathy}\n{question}" if empathy else question
    return raw_text.strip()


# 후속 질문 생성: Redis 세션(assessment_id)의 설문/프로필/질문·답변 이력을
# 프롬프트에 넣어 다음 질문을 만든다. 4문항이 끝나면 종합 결과를 돌려준다.
async def generate_follow_up_question(
    payload: FollowUpRequest,
) -> InterviewFlowResponse:
    session = await resolve_interview_session(
        assessment_id=payload.assessment_id,
    )

    # Redis 세션이 만료됐으면 프론트가 보내준 이전 기록으로 복구한다.
    if not session.history and payload.previous_turns:
        session.history = list(payload.previous_turns)

    # 직전 질문(마지막 턴)에 이번 요청의 답변을 채운다.
    answer = (payload.answer or "").strip()
    if answer and session.history:
        last_turn = session.history[-1]
        if not last_turn.answer:
            last_turn.answer = answer

    # 4번째 질문까지 끝났다면 면접은 종료다. 답변은 저장하되 더 질문하지 않고,
    # 최종 결과(피드백 + 품종 추천)는 /api/v1/ai/interview/result에서 한 번에 준다.
    if is_interview_complete(session):
        await save_session(session)
        raise InterviewCompletedError(
            "면접이 이미 끝났습니다. 최종 결과는 POST /api/v1/ai/interview/result로 "
            "조회하세요."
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

    return question_response(session, message, len(session.history))
