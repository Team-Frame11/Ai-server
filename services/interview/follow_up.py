from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from services.llm.usage import log_usage
from models.session import InterviewTurn
from schemas.interview import (
    ApplicantProfile,
    FollowUpRequest,
)
from schemas.interview_flow import (
    TOTAL_INTERVIEW_QUESTIONS,
    InterviewFlowResponse,
)
from services.llm.context import (
    personality_from_answers,
    preference_object,
    profile_object,
    survey_object,
)
from services.interview.answer_guard import (
    ANSWER_CHECK_PROMPT,
    MAX_REASKS,
    answer_status,
    is_problem,
    reask_message,
)
from services.interview.flow import (
    INTERVIEW_AREAS,
    InterviewCompletedError,
    is_interview_complete,
    question_response,
    reask_response,
    resolve_interview_session,
)
from services.interview.session import (
    append_turn_to_session,
    interview_memory,
    save_session,
)

logger = logging.getLogger(__name__)

LLM = create_llm(500)


# 시스템 프롬프트 -> JSON 객체로 전달
# 매 턴 반복되는 고정 비용이라 규칙만 남기고 입력 설명/예시는 최소화한다.
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 면접관",
    "task": (
        "지원자 프로필·검사 결과·면접 기록을 근거로 다음 질문 1개를 만든다. "
        f"면접은 총 {TOTAL_INTERVIEW_QUESTIONS}문항이다."
    ),
    "input": {
        "profile": "주거/부재시간/동거인·아이·반려동물/알레르기/양육 경험",
        "survey": "설문 답변을 문장으로 바꾼 사실(프로필 + 문항별 답변 뜻)",
        "personality": "NEO/ANGER/PCLR 원점수",
        "preference": "PREF 6문항 답변",
        "interview": {
            "questions": "이미 한 질문 목록",
            "answers": "questions와 같은 순서의 답변. 없으면 null",
            "coveredAreas": "이미 다룬 영역",
            "currentAnswer": "이번 요청에 들어온 답변. answerStatus 판정 대상",
            "answersNote": "answers는 이전 답변 원문이다. 마지막 답변이 방금 들어온 답변이다.",
            "questionNumber": "이번 질문 번호",
            "totalQuestions": f"전체 문항 수 ({TOTAL_INTERVIEW_QUESTIONS})",
        },
    },
    "rules": [
        "questions에 있는 질문과 같은 내용을 다시 묻지 않는다.",
        "answers의 이전 답변을 먼저 읽고, 답변에 나온 구체적인 표현"
        "(시간·횟수·장소·대상·계획·감정)을 근거로 파고들어 묻는다.",
        "예: '아침저녁으로 산책한다'고 답했으면 몇 분씩 하는지, 비 오는 날은 어떻게 하는지 묻는다.",
        "이전 답변끼리 어긋나거나 빠진 부분이 있으면 그 부분을 확인한다.",
        "이미 충분히 확인된 사실은 그대로 다시 묻지 않는다.",
        "자연스러우면 이전 답변을 짧게 인용해 이어서 묻는다.",
        f"아직 안 다룬 영역 중 판단에 중요한 것 하나를 고른다: {', '.join(INTERVIEW_AREAS)}.",
        "주거/주소/직장/부재시간/동거인/반려동물/알레르기/자녀/양육 경험이 비어 있으면 먼저 묻는다.",
        "survey의 설문 사실을 먼저 읽는다. 답변이 없는 영역은 survey 내용을 근거로 "
        "구체화해서 묻는다. 단, 이미 충분히 확인된 내용은 다시 묻지 않는다.",
        "면접 답변이 survey의 사실과 다르면(예: 프로필 주거 형태 '아파트'인데 면접에서 "
        "'주택'이라고 함) 어느 쪽이 맞는지 확인 질문으로 바로잡는다. 추궁하지 않는다.",
        "성격검사 점수나 설문 문항 원문을 그대로 인용하거나 판정 문구를 만들지 않는다.",
        "한국어로, 공감·인사말 없이 질문 문장 1개만 출력한다.",
        "한 문장 25~45자, 한 번에 한 가지만 묻는다.",
        "questionNumber가 totalQuestions와 같으면 남은 핵심 확인 하나만 묻고 끝낸다.",
    ],
    "answerCheck": ANSWER_CHECK_PROMPT,
    "output": {
        "answerStatus": "ok | profanity | nonsense (currentAnswer 판정)",
        "reaskMessage": (
            "answerStatus가 ok가 아니면 다시 답해 달라는 주의 문장 1개, ok면 빈 문자열"
        ),
        "question": "지원자에게 던질 다음 질문 1개",
        "area": f"{', '.join(INTERVIEW_AREAS)} 중 하나",
    },
})

# LLM을 쓸 수 없을 때 대신 던지는 기본 후속 질문
FALLBACK_QUESTION = "하루 중 돌봄에 쓸 수 있는 시간은 어느 정도인가요?"

# 9문항이 모두 끝난 뒤 질문 API를 다시 부른 경우의 안내 문구
INTERVIEW_COMPLETED_MESSAGE = (
    "면접이 이미 끝났습니다. 최종 결과는 POST /api/ai/interview/result로 조회하세요."
)


# Redis 세션의 설문/프로필 + 면접 기억을 LLM 입력으로 만든다.
# 대화록 전체 대신 질문 원문 + 압축된 답변만 보낸다.
def _input_object(payload: FollowUpRequest, session) -> Dict[str, Any]:
    input_obj: Dict[str, Any] = {}

    profile = None
    if session.assessment.profile:
        profile = ApplicantProfile(**session.assessment.profile)
    input_obj["profile"] = profile_object(profile)["profile"]

    # 설문 답변 숫자를 문항 원문 + 답변 뜻으로 풀어 다음 질문의 근거로 쓴다.
    input_obj.update(
        survey_object(
            session.assessment.raw_answers,
            session.assessment.preference,
            profile,
        )
    )

    personality = personality_from_answers(session.assessment.raw_answers)
    if personality is not None:
        input_obj["personality"] = personality

    preference = preference_object(session.assessment.preference)
    if preference:
        input_obj["preference"] = preference["preference"]

    input_obj.update(interview_memory(session.history))
    # 이번 요청의 답변은 아직 기록에 반영되기 전이므로 따로 붙여 판정 대상임을 알린다.
    answer = (payload.answer or "").strip()
    if answer:
        input_obj["interview"]["currentAnswer"] = answer[:600]

    # 이번에 만들 질문의 순번과 전체 질문 수: 남은 질문에 맞춰 영역을 배분한다.
    input_obj["interview"]["questionNumber"] = len(session.history) + 1
    input_obj["interview"]["totalQuestions"] = TOTAL_INTERVIEW_QUESTIONS
    return input_obj


# 질문 메세지만 반환한다 (공감 문장은 붙이지 않는다).
def _render_message(data: Dict[str, Any], raw_text: str) -> str:
    question = str(data.get("question") or "").strip()
    return question or raw_text.strip()


# AI가 쓴 "다시 답변해 주세요" 주의 문장 (없으면 빈 문자열).
def _reask_text(data: Dict[str, Any]) -> str:
    return str(
        data.get("reaskMessage") or data.get("reask_message") or ""
    ).strip()


# LLM이 고른 확인 영역을 INTERVIEW_AREAS 값으로 정규화한다.
# 목록에 없는 값은 저장하지 않는다(잘못된 기억이 쌓이는 것을 막는다).
def _area_of(data: Dict[str, Any]) -> Optional[str]:
    raw = str(data.get("area") or "").strip()
    if not raw:
        return None
    if raw in INTERVIEW_AREAS:
        return raw
    for area in INTERVIEW_AREAS:
        if area in raw or raw in area:
            return area
    return None


# 후속 질문 생성: Redis 세션(assessment_id)의 설문/프로필/질문·답변 이력을
# 프롬프트에 넣어 다음 질문을 만든다. 9문항이 끝나면 종합 결과를 돌려준다.
async def generate_follow_up_question(
    payload: FollowUpRequest,
) -> InterviewFlowResponse:
    session = await resolve_interview_session(
        assessment_id=payload.assessment_id,
    )

    # Redis 세션이 만료됐으면 프론트가 보내준 이전 기록으로 복구한다.
    if not session.history and payload.previous_turns:
        session.history = list(payload.previous_turns)

    # 이번 요청의 답변이 붙을 직전 질문(마지막 미답변 턴).
    answer = (payload.answer or "").strip()
    pending: Optional[InterviewTurn] = None
    if answer and session.history and not session.history[-1].answer:
        pending = session.history[-1]

    # 9번째 질문까지 끝나고 새로 판정할 답변도 없으면 면접은 종료다.
    # 최종 결과(피드백 + 품종 추천)는 /api/ai/interview/result에서 한 번에 준다.
    if is_interview_complete(session) and pending is None:
        await save_session(session)
        raise InterviewCompletedError(INTERVIEW_COMPLETED_MESSAGE)

    area: Optional[str] = None
    status: Optional[str] = None
    reask_text = ""
    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(_input_object(payload, session))),
        ]
        response = await LLM.ainvoke(messages)
        log_usage("interview.follow_up", response)
        raw_text = response.content
        try:
            data = extract_json(raw_text)
            message = _render_message(data, raw_text)
            area = _area_of(data)
            status = answer_status(data)
            reask_text = _reask_text(data)
        except Exception:
            message = (raw_text or "").strip() or FALLBACK_QUESTION
    except Exception as e:
        # LLM 서버 미기동/응답 오류 시에도 면접이 이어지도록 기본 후속 질문을 씀
        logger.warning(
            "[follow_up] LLM 질문 생성 실패, fallback 질문 사용: %s: %s",
            type(e).__name__, e,
        )
        message = FALLBACK_QUESTION

    # AI가 욕설/이상한 답변으로 판정하면 새 질문을 만들지 않고,
    # 같은 질문에 다시 답해 달라는 안내를 그대로 내려준다.
    if pending is not None and is_problem(status) and pending.reask_count < MAX_REASKS:
        pending.reask_count += 1
        await save_session(session)
        position = next(
            index
            for index, turn in enumerate(session.history)
            if turn is pending
        )
        logger.info("[follow_up] 부적절한 답변(%s), 같은 질문 재요청", status)
        return reask_response(
            session,
            reask_message(status, reask_text, pending.question),
            position + 1,
        )

    # 정상 답변(또는 재요청 횟수 초과)이면 직전 질문의 답변으로 기록한다.
    if pending is not None:
        pending.answer = answer

    # 마지막(9번째) 답변까지 기록되면 면접은 끝난다.
    if is_interview_complete(session):
        await save_session(session)
        raise InterviewCompletedError(INTERVIEW_COMPLETED_MESSAGE)

    logger.info("[follow_up] %s (area=%s)", message, area)

    turn = InterviewTurn(question=message, area=area)
    session = await append_turn_to_session(session, turn)

    return question_response(session, message, len(session.history))
