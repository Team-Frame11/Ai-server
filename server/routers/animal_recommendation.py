from fastapi import APIRouter, HTTPException

from ai.recommendation.animal_recommender import recommend_animals_ai
from ai.recommendation.preference_matching import PreferenceValidationError
from server.schemas.animals import (
    BreedRecommendationRequest,
    BreedRecommendationResponse,
    RecommendationItem,
)

router = APIRouter()

animal_recommendation_router = router


@router.post("/recommend", response_model=BreedRecommendationResponse, response_model_exclude_none=True)
async def recommend_breed(payload: BreedRecommendationRequest) -> BreedRecommendationResponse:
    # 유기견 목록 + PREF 선호 답변 -> AI 견종 추천.
    try:
        result = await recommend_animals_ai(payload.animals, payload.preference.model_dump())
    except PreferenceValidationError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": str(e), "field": e.field, "validation_detail": e.detail},
        )

    return BreedRecommendationResponse(
        applicant_id=payload.applicant_id,
        recommendations=[RecommendationItem(**rec) for rec in result["recommendations"]],
        source=result["source"],
        algorithmRanking=result["algorithmRanking"],
        notes=(
            "AI 추천: 사용자 선호 근거를 인용한 이유가 포함되어 있습니다."
            if result["source"] == "ai"
            else "LLM을 사용할 수 없어 알고리즘 적합도 순위로 추천했습니다."
        ),
    )