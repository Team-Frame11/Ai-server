from fastapi import APIRouter, HTTPException

from schemas.breed import BreedAnalysisRequest, BreedAnalysisResponse
from services.recommendation.breed_analysis import analyze_breed_images

router = APIRouter()

breed_router = router


# 이미지 URL 목록(base64 아님)을 받아 각 견종 분류 결과를 고유값과 함께 반환
@router.post("/analyze", response_model=BreedAnalysisResponse)
def analyze_breed(payload: BreedAnalysisRequest) -> BreedAnalysisResponse:
    if not payload.breeds:
        raise HTTPException(status_code=400, detail="분석할 이미지가 없습니다.")

    return analyze_breed_images(payload)
