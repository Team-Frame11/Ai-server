from fastapi import APIRouter, BackgroundTasks, HTTPException

from schemas.breed import BreedAnalysisRequest
from services.recommendation.breed_analysis import analyze_and_callback

router = APIRouter()

breed_router = router


# 즉시 200 ACK 후 백그라운드에서 분석 -> 콜백 URL로 POST
@router.post("/analyze", status_code=200)
def analyze_breed(payload: BreedAnalysisRequest, background_tasks: BackgroundTasks):
    if not payload.breeds:
        raise HTTPException(status_code=400, detail="분석할 이미지가 없습니다.")

    background_tasks.add_task(analyze_and_callback, payload)

    return {"ok": True}
