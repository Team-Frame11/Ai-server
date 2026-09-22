import base64

from fastapi import APIRouter, HTTPException

from ai.breed_classifier.dog_breed import classify_dog_breed
from server.schemas.breed import BreedAnalysisRequest, BreedAnalysisResponse

router = APIRouter()

breed_router = router

# 강아지 이미지(base64)를 받아 견종 분류 결과를 반환
@router.post("/breed", response_model=BreedAnalysisResponse)
def analyze_breed(payload: BreedAnalysisRequest) -> BreedAnalysisResponse:
    try:
        image_bytes = base64.b64decode(payload.image_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail={"error": "invalid image_base64"})
    result = classify_dog_breed(image_bytes, top_k=5)
    return BreedAnalysisResponse(
        top_prediction=result["top_prediction"],
        predictions=result["predictions"],
    )