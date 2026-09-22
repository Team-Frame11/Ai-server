from __future__ import annotations

from typing import Any, Dict

from ai.analysis.personality_analysis import analyze_personality_ai
from ai.recommendation.personality_matching import recommend_breeds_by_personality_ai
from ai.recommendation.preference_matching import PreferenceValidationError
from algo.question_calculating import comprehensive_verdict, to_json_data
from server.schemas.assessment import (
    PersonalityTestRequest,
    PersonalityTestResponse,
    VerdictItem,
)
from server.services.questionnaire import QuestionnaireValidationError


# 성격검사 전체 평가 실행
async def run_personality_assessment(payload: PersonalityTestRequest) -> PersonalityTestResponse:
    # 입양 적합성 판정 (알고리즘)
    final = comprehensive_verdict(
        neo_a=payload.neo,
        anger_a=payload.anger,
        pclr_a=payload.pclr,
    )
    data = to_json_data(final)

    # AI 성격 분석 (PREF 제외 3개 검사 + 면접 기록 + 프로필 -> 항목별 JSON + 성격 벡터)
    analysis = await analyze_personality_ai(
        neo=payload.neo,
        anger=payload.anger,
        pclr=payload.pclr,
        profile=payload.profile,
    )

    # 성격 기반 견종 추천 (PREF 답변이 있으면 함께 고려)
    try:
        recommendation = (
            await recommend_breeds_by_personality_ai(analysis, payload.preference or None)
            if payload.preference
            else None
        )
    except (QuestionnaireValidationError, PreferenceValidationError) as e:
        recommendation = {"error": str(e)}

    return PersonalityTestResponse(
        personalityAnalysis=analysis,
        verdict=VerdictItem(
            overall=data["verdict"]["overall"],
            grade=data["verdict"]["grade"],
            gradeComment=data["verdict"]["gradeComment"],
            flags=data["verdict"]["flags"],
        ),
        breedRecommendation=recommendation,
        preferenceMatching=recommendation,
        raw_request={
            "neo": payload.neo,
            "preference": payload.preference,
            "anger": payload.anger,
            "pclr": payload.pclr,
        },
    )
