from fastapi import APIRouter

from ai.kind.dog_breed import classify_dog_breed

router = APIRouter()

breed_router = router

# 실제 이미지 받아와야 됌(현재는 예시임)
@router.post("/breed")
def analyze_breed() -> dict:
    return classify_dog_breed("ai/kind/images/dog_imgEx.png")