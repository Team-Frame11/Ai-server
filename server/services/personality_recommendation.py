from __future__ import annotations

from typing import Any, Dict, List, Optional

from ai.analysis.personality_analysis import analyze_personality_ai
from ai.recommendation.personality_matching import recommend_breeds_by_personality_ai
from ai.recommendation.preference_matching import PreferenceValidationError
from server.schemas.assessment import (
    PersonalityAnalysisAI,
    PersonalityRecommendationRequest,
    PersonalityRecommendationResponse,
)
from server.schemas.session import InterviewTurn
from server.services.interview_session import get_session
from server.services.questionnaire import QuestionnaireValidationError

# 면접 기록을 가져옴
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


async def run_personality_recommendation(
    payload: PersonalityRecommendationRequest,
) -> PersonalityRecommendationResponse:
    turns = await _load_interview_turns(payload.session_id, payload.previous_turns)

    # 성격 도출 (3개 검사 + AI 면접 + 상세 프로필, PREF 제외)
    analysis = await analyze_personality_ai(
        neo=payload.neo,
        anger=payload.anger,
        pclr=payload.pclr,
        interview_turns=_to_interview_input(turns),
        profile=payload.profile,
    )

    # 성격 기반 견종 추천 (PREF가 있으면 함께 고려)
    try:
        recommendation = await recommend_breeds_by_personality_ai(
            personality_result=analysis,
            preference=payload.preference or None,
        )
    except (QuestionnaireValidationError, PreferenceValidationError) as e:
        recommendation = {"error": str(e)}

    return PersonalityRecommendationResponse(
        applicant_id=payload.applicant_id,
        personalityAnalysis=PersonalityAnalysisAI(**analysis),
        breedRecommendation=recommendation,
        sources_used={
            "tests": True,
            "interview_history": bool(turns),
            "preference": bool(payload.preference),
            "profile": payload.profile is not None,
        },
    )
