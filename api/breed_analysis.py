from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from schemas.breed import BreedAnalysisRequest
from services.llm import image_classifier
from services.recommendation.breed_analysis import analyze_and_callback, callback_status

router = APIRouter()

breed_router = router


# 즉시 200 ACK 후 백그라운드에서 분석 -> 콜백 URL로 POST
@router.post("/analyze", status_code=200)
def analyze_breed(payload: BreedAnalysisRequest, background_tasks: BackgroundTasks):
    if not payload.breeds:
        raise HTTPException(status_code=400, detail="분석할 이미지가 없습니다.")

    background_tasks.add_task(analyze_and_callback, payload)

    return {"ok": True}


# 배포 환경(EC2)에서 로컬 모델이 실제로 로딩/추론되는지 확인하는 진단용 엔드포인트.
# image_url을 넘기면 그 이미지로 바로 추론까지 수행해 결과를 함께 돌려준다.
@router.get("/model/status")
def model_status(
    image_url: Optional[str] = Query(
        None,
        description="지정하면 이 이미지로 추론까지 수행합니다.",
        examples=["https://image/a.jpg"],
    ),
) -> dict:
    status = image_classifier.model_status()
    # 분석 결과를 돌려줄 콜백 설정도 함께 노출한다(운영에서 결과가 안 올 때 바로 확인).
    status["callback"] = callback_status()

    if image_url:
        try:
            image_bytes = image_classifier.fetch_image_from_url(image_url)
            status["prediction"] = image_classifier.classify_dog_breed(image_bytes, top_k=3)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"모델 추론 실패: {type(exc).__name__}: {exc}",
            )

    return status
