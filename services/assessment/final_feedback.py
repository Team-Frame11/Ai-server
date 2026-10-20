from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.session import InterviewSession, InterviewTurn
from schemas.assessment import (
    FinalFeedbackRequest,
    FinalFeedbackResponse,
    PersonalityAnalysisAI,
    VerdictItem,
)
from schemas.interview import ApplicantProfile
from services.assessment.assessment_store import (
    AssessmentNotFoundError,
    clear_questionnaire_tests,
    get_assessment,
    has_questionnaire_tests,
    resolve_session,
    save_personality_analysis,
)
from services.assessment.personality_analysis import analyze_personality_ai
from services.assessment.scoring_rules import comprehensive_verdict, to_json_data
from services.interview.session import check_session_owner, normalize_applicant_id
from services.session_errors import SessionOwnerMismatchError


# 면접 기록을 세션(통합 session_id) 또는 previous_turns에서 가져옴
def _load_interview_turns(
    session: Optional[InterviewSession],
    previous_turns: Optional[List[InterviewTurn]],
) -> List[InterviewTurn]:
    if session is not None and session.history:
        return list(session.history)
    if previous_turns:
        return list(previous_turns)
    return []


# 면접 기록을 성격 분석기 입력 형태({"question", "answer"})로 변환
def _to_interview_input(turns: List[InterviewTurn]) -> List[Dict[str, Any]]:
    return [
        {"question": turn.question, "answer": turn.answer}
        for turn in turns
    ]


# 검사 결과 + 면접 + 프로필 -> AI 최종 피드백
async def run_final_feedback(payload: FinalFeedbackRequest) -> FinalFeedbackResponse:
    session = await resolve_session(
        session_id=payload.session_id,
        assessment_id=payload.assessment_id,
        applicant_id=payload.applicant_id,
    )

    if session is not None:
        check_session_owner(session, payload.applicant_id)

    assessment_id = (
        session.assessment.assessment_id
        if session is not None and session.assessment.assessment_id
        else payload.assessment_id
    )
    record = await get_assessment(assessment_id) if assessment_id else None
    if record is None or not has_questionnaire_tests(record):
        raise AssessmentNotFoundError(
            f"session_id/assessment_id에 해당하는 3개 검사(NEO/ANGER/PCLR) 결과가 "
            f"없거나 이미 소비되었습니다: {assessment_id or payload.session_id or payload.applicant_id}"
        )

    request_owner = normalize_applicant_id(payload.applicant_id)
    record_owner = normalize_applicant_id(record.applicant_id)
    if request_owner and record_owner and record_owner != request_owner:
        raise SessionOwnerMismatchError(
            f"검사 결과의 applicant_id={record_owner}와 요청 applicant_id={request_owner}가 다릅니다."
        )

    turns = _load_interview_turns(session, payload.previous_turns)
    if not turns and record.interview_turns:
        turns = [
            InterviewTurn(
                question=str(turn.get("question") or ""),
                answer=turn.get("answer"),
            )
            for turn in record.interview_turns
        ]
    interview_input = _to_interview_input(turns)

    # 프로필은 요청 값을 우선 쓰고, 없으면 검사 제출 때 저장해 둔 값을 쓴다.
    profile: Optional[ApplicantProfile] = payload.profile
    if profile is None:
        stored_profile = (
            session.assessment.profile
            if session is not None and session.assessment.profile is not None
            else record.profile
        )
        if stored_profile is not None:
            profile = ApplicantProfile(**stored_profile)

    # 입양 적합성 판정은 저장된 원점수로 다시 계산한다 (알고리즘)
    final = comprehensive_verdict(
        neo_a=record.neo,
        anger_a=record.anger,
        pclr_a=record.pclr,
    )
    data = to_json_data(final)

    # AI 성격 분석 (PREF 제외, 3개 검사 + 면접 + 프로필)
    analysis = await analyze_personality_ai(
        neo=record.neo,
        anger=record.anger,
        pclr=record.pclr,
        interview_turns=interview_input,
        profile=profile,
    )

    # 최종 피드백 결과는 검사 결과를 가진 통합 세션에 저장한다.
    # 새 흐름에서는 session_id == assessment_id이므로 같은 키를 사용한다.
    canonical_session_id = record.assessment_id

    response = FinalFeedbackResponse(
        applicant_id=record.applicant_id,
        session_id=canonical_session_id,
        assessment_id=record.assessment_id,
        personalityAnalysis=PersonalityAnalysisAI(**analysis),
        verdict=VerdictItem(
            overall=data["verdict"]["overall"],
            grade=data["verdict"]["grade"],
            gradeComment=data["verdict"]["gradeComment"],
            flags=data["verdict"]["flags"],
        ),
        sources_used={
            "tests": True,
            "interview_history": bool(turns),
            "profile": profile is not None,
        },
    )

    # 품종 추천이 AI 성격 분석과 면접 원문을 다시 조회하지 않도록 세션에 남겨 둔다.
    await save_personality_analysis(
        record.assessment_id,
        analysis,
        interview_input,
        session_id=canonical_session_id,
        profile=profile.model_dump() if profile is not None else None,
        applicant_id=payload.applicant_id,
    )

    # 최종 피드백이 성공했으니 쓴 3개 검사(+profile)를 소비
    # 세션은 면접 기록/프로필/PREF를 위해 유지된다.
    await clear_questionnaire_tests(record.assessment_id)

    return response
