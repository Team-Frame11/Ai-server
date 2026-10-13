from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

from services.llm.image_classifier import MIXED_BREED_LABEL, analyze_breeds_from_urls
from services.recommendation.preference_matching import breed_name_ko
from schemas.breed import BreedAnalysisRequest, BreedAnalysisResponse, BreedResultItem

_MAX_WORKERS = 8

# breed_traits.json에 없는 라벨의 한국어 표기
_SPECIAL_NAME_KO: Dict[str, str] = {
    MIXED_BREED_LABEL: MIXED_BREED_LABEL,  # "믹스견"
    "unknown": "알 수 없음",
}


# 이미지 분류 라벨 -> 한국어명 (breed_traits.json의 nameKo를 사용)
def _name_ko(label: str) -> str:
    return breed_name_ko(label) or _SPECIAL_NAME_KO.get(label, label)


# 이미지 URL 목록을 받아 각 견종 분류 결과를 반환
def analyze_breed_images(payload: BreedAnalysisRequest) -> BreedAnalysisResponse:
    items = payload.breeds

    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(items))) as executor:
        results: List[List[Dict[str, Any]]] = list(
            executor.map(analyze_breeds_from_urls, [[item] for item in items])  # type: ignore[arg-type]
        )

    return BreedAnalysisResponse(
        breeds=[
            BreedResultItem(id=r["id"], breed=_name_ko(r["breed"]))
            for group in results
            for r in group
        ]
    )
