from __future__ import annotations

from schemas.breed import (
    BreedPreferenceRecommendationRequest,
    BreedPreferenceRecommendationResponse,
)
from services.assessment.assessment_store import (
    AssessmentNotFoundError,
    clear_preference,
    get_assessment,
)
from services.recommendation.preference_matching import recommend_top_breed

async def recommend_breed_by_assessment(
    payload: BreedPreferenceRecommendationRequest,
) -> BreedPreferenceRecommendationResponse:
    record = await get_assessment(payload.assessment_id)
    if record is None or not record.preference:
        raise AssessmentNotFoundError(
            f"assessment_id에 해당하는 PREF 검사 결과가 없거나 이미 소비되었습니다: {payload.assessment_id}"
        )

    best = recommend_top_breed(record.preference)

    await clear_preference(record.assessment_id)

    return BreedPreferenceRecommendationResponse(recommendation=best["nameKo"])