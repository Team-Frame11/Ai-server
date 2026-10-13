from fastapi import APIRouter, HTTPException

from schemas.breed import (
    BreedPreferenceRecommendationRequest,
    BreedPreferenceRecommendationResponse,
)
from services.assessment.assessment_store import AssessmentNotFoundError
from services.recommendation.breed_recommendation import recommend_breed_by_assessment
from services.recommendation.preference_matching import PreferenceValidationError

router = APIRouter()

breed_recommendation_router = router


@router.post("/recommend", response_model=BreedPreferenceRecommendationResponse)
async def recommend_breed_by_preference(
    payload: BreedPreferenceRecommendationRequest,
) -> BreedPreferenceRecommendationResponse:
    try:
        return await recommend_breed_by_assessment(payload)
    except AssessmentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PreferenceValidationError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": str(e), "field": e.field, "validation_detail": e.detail},
        )
