from __future__ import annotations

from typing import Optional

from models.session import InterviewSession, InterviewTurn
from schemas.assessment import FinalFeedbackRequest
from schemas.interview import InterviewResultRequest, InterviewResultResponse
from schemas.interview_flow import (
    TOTAL_INTERVIEW_QUESTIONS,
    InterviewFlowResponse,
)
from services.assessment.assessment_store import (
    AssessmentNotFoundError,
    get_assessment,
    resolve_session,
)
from services.assessment.final_feedback import run_final_feedback
from services.interview.final_verdict import (
    TotalVerdict,
    decide_total,
    generate_total_verdict,
)
from services.interview.session import get_session, save_session
from services.recommendation.breed_recommendation import recommend_breed_by_assessment


# 9문항 면접이 끝난 뒤 질문 생성 API를 다시 불렀을 때의 신호.
# 최종 결과는 /api/ai/interview/result 한 곳에서만 내려준다.
class InterviewCompletedError(ValueError):
    pass


# 9개 질문이 고루 다뤄야 하는 확인 영역.
# 질문은 짧게 유지하고, 영역을 넓혀 다양한 상황을 확인한다.
REQUIRED_INTERVIEW_AREAS = [
    "하루 일과와 돌봄 시간",
    "주거 환경과 반려동물 허용 여부",
    "가족·동거인 동의와 역할",
    "비용·병원·운동 계획",
    "장기적인 책임과 생활 변화 대처",
]
OPTIONAL_INTERVIEW_AREAS = [
    "입양 동기와 각오",
    "기존 반려동물·아이와의 관계",
    "알레르기·건강 상태",
    "양육 경험과 실패 극복",
    "문제 행동이나 갑작스러운 상황 대처",
    "유기동물 적응 기간·분리불안 이해",
]
INTERVIEW_AREAS = REQUIRED_INTERVIEW_AREAS + OPTIONAL_INTERVIEW_AREAS
REQUIRED_AREAS_BY = 6


def missing_required_areas(history: list[InterviewTurn]) -> list[str]:
    covered = {turn.area for turn in history if turn.area}
    return [area for area in REQUIRED_INTERVIEW_AREAS if area not in covered]


# 질문 생성 API들이 공통으로 쓰는 검사 번들 조회.
# assessment_id가 없으면 설문 결과가 없는 것이므로 404로 알린다.
async def resolve_interview_session(
    assessment_id: Optional[str] = None,
) -> InterviewSession:
    identifier = (assessment_id or "").strip() or None
    session = await resolve_session(assessment_id=identifier)
    if session is None:
        raise AssessmentNotFoundError(
            f"assessment_id가 없습니다: {identifier or '(없음)'}. "
            "설문 제출로 발급받은 assessment_id인지 확인해 주세요."
        )
    return session


# 응답에 쓰는 검사 ID.
def assessment_id_of(session: InterviewSession) -> str:
    return session.assessment_id


# 지금까지 생성된 질문 수
def asked_count(session: InterviewSession) -> int:
    return len(session.history)


# 아직 답변을 기다리는 질문
def pending_turn(session: InterviewSession) -> Optional[InterviewTurn]:
    return next(
        (turn for turn in reversed(session.history) if turn.answer is None),
        None,
    )


# 면접이 끝났는지 (9문항을 모두 물었는지)
def is_interview_complete(session: InterviewSession) -> bool:
    return asked_count(session) >= TOTAL_INTERVIEW_QUESTIONS


# 질문 응답 payload
def question_response(
    session: InterviewSession,
    question: str,
    question_number: int,
) -> InterviewFlowResponse:
    return InterviewFlowResponse(
        assessment_id=assessment_id_of(session),
        end=question_number >= TOTAL_INTERVIEW_QUESTIONS,
        question=question,
        question_number=question_number,
        total_questions=TOTAL_INTERVIEW_QUESTIONS,
        question_count=asked_count(session),
    )


# 답변이 부적절해 같은 질문을 다시 물을 때의 응답.
# 새 질문을 추가하지 않았으므로 질문 수는 그대로이고 면접도 끝나지 않는다.
def reask_response(
    session: InterviewSession,
    message: str,
    question_number: int,
) -> InterviewFlowResponse:
    return InterviewFlowResponse(
        assessment_id=assessment_id_of(session),
        end=False,
        question=message,
        question_number=min(question_number, TOTAL_INTERVIEW_QUESTIONS),
        total_questions=TOTAL_INTERVIEW_QUESTIONS,
        question_count=asked_count(session),
    )


# 9문항이 끝난 뒤 LLM이 모든 자료를 종합한 최종 피드백을 만든다.
# 결과는 번들에 저장해 두고 재호출 시 같은 문장/합격 여부를 돌려준다.
async def build_total_verdict(session: InterviewSession) -> TotalVerdict:
    if session.final_report:
        cached = session.final_report.get("total_verdict")
        if cached:
            cached_total = session.final_report.get("total")
            return TotalVerdict(
                total_verdict=str(cached),
                total=(
                    cached_total
                    if isinstance(cached_total, bool)
                    else decide_total(
                        str(cached),
                        bool(session.final_report.get("passed", True)),
                    )
                ),
            )

    feedback = await run_final_feedback(
        FinalFeedbackRequest(assessment_id=session.assessment_id)
    )

    # 최종 피드백이 번들의 검사/프로필/면접 기록을 갱신했으므로 다시 읽어 쓴다.
    fresh = await get_session(session.assessment_id) or session
    verdict = await generate_total_verdict(
        feedback,
        profile=fresh.assessment.profile,
        preference=fresh.assessment.preference,
        turns=fresh.history,
        species=fresh.species,
    )

    fresh.final_report = {
        "total_verdict": verdict.total_verdict,
        "total": verdict.total,
        "passed": feedback.passed,
    }
    await save_session(fresh)
    return verdict


# 이미 만들어 둔 최종 결과(피드백 문장 + 품종 추천)가 있으면 그대로 돌려준다.
# 검사/PREF는 한 번만 소비되므로 재호출 시에도 같은 결과를 줘야 한다.
def _cached_result(session: InterviewSession) -> Optional[InterviewResultResponse]:
    report = session.final_report or {}
    total_verdict = str(report.get("total_verdict") or "").strip()
    recommendation = report.get("recommendation")
    if not total_verdict or not isinstance(recommendation, dict):
        return None
    report_total = report.get("total")
    total = (
        report_total
        if isinstance(report_total, bool)
        else decide_total(total_verdict, bool(report.get("passed", True)))
    )
    return InterviewResultResponse(
        total_verdict=total_verdict,
        total=total,
        **recommendation,
    )


# 최종 피드백 문장 + 견종 추천을 한 번에 만든다.
# 1) 설문/프로필/면접을 종합해 최종 피드백 문장을 쓴다.
# 2) PREF 후보를 LLM이 고른 뒤, 일반 백엔드 품종 DB(breed.json) 목록에서
#    가장 비슷한 견종명으로 맞춰 돌려준다.
async def build_interview_result(
    payload: InterviewResultRequest,
) -> InterviewResultResponse:
    assessment_id = (payload.assessment_id or "").strip()
    session = await resolve_session(assessment_id=assessment_id)
    if session is None:
        raise AssessmentNotFoundError(
            f"assessment_id가 없습니다: {payload.assessment_id or '(없음)'}. "
            "설문 제출로 발급받은 assessment_id인지 확인해 주세요."
        )

    cached = _cached_result(session)
    if cached is not None:
        return cached

    record = await get_assessment(assessment_id)
    if record is None or not record.preference:
        raise AssessmentNotFoundError(
            f"설문/면접 결과가 없거나 이미 소비되었습니다: {payload.assessment_id}"
        )

    verdict = await build_total_verdict(session)

    recommendation = await recommend_breed_by_assessment(assessment_id=assessment_id)

    fresh = await get_session(assessment_id) or session
    fresh.final_report = {
        **(fresh.final_report or {}),
        "recommendation": recommendation.model_dump(),
    }
    await save_session(fresh)

    return InterviewResultResponse(
        total_verdict=verdict.total_verdict,
        total=verdict.total,
        **recommendation.model_dump(),
    )
