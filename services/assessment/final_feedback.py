from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.session import InterviewTurn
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
)
from services.assessment.personality_analysis import analyze_personality_ai
from services.assessment.scoring_rules import comprehensive_verdict, to_json_data
from services.interview.session import get_session

# 면접 기록을 session_id(Redis) 또는 previous_turns에서 가져옴
async def _load_interview_turns(
    session_id: Optional[str],
    previous_turns: Optional[List[InterviewTurn]],
) -> List[InterviewTurn]:
    if session_id:
        session = await get_session(session_id)
        if session is not None and session.history:
            return session.history
    return list(previous_turns or [])


# 면접 기록을 성격 분석기 입력 형태({"question", "answer"})로 변환
def _to_interview_input(turns: List[InterviewTurn]) -> List[Dict[str, Any]]:
    return [
        {"question": turn.question, "answer": turn.answer}
        for turn in turns
    ]


# 검사 결과 + 면접 + 프로필 -> AI 최종 피드백
async def run_final_feedback(payload: FinalFeedbackRequest) -> FinalFeedbackResponse:
    record = await get_assessment(payload.assessment_id)
    if record is None or not has_questionnaire_tests(record):
        raise AssessmentNotFoundError(
            f"assessment_id에 해당하는 3개 검사(NEO/ANGER/PCLR) 결과가 없거나 이미 소비되었습니다: "
            f"{payload.assessment_id}"
        )

    turns = await _load_interview_turns(payload.session_id, payload.previous_turns)

    # 프로필은 요청 값을 우선 쓰고, 없으면 검사 제출 때 저장해 둔 값을 쓴다.
    profile: Optional[ApplicantProfile] = payload.profile
    if profile is None and record.profile is not None:
        profile = ApplicantProfile(**record.profile)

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
        interview_turns=_to_interview_input(turns),
        profile=profile,
    )

    response = FinalFeedbackResponse(
        applicant_id=record.applicant_id,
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

    # 최종 피드백이 성공했으니 쓴 3개 검사(+profile)를 소비
    # PREF까지 이미 소비됐다면 키 자체가 삭제
    await clear_questionnaire_tests(record.assessment_id)

    return response
