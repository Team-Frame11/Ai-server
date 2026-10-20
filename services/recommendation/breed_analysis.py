from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import httpx

from services.llm.image_classifier import MIXED_BREED_LABEL, analyze_breeds_from_urls
from services.recommendation.preference_matching import breed_name_ko
from schemas.breed import BreedAnalysisRequest, BreedAnalysisResponse, BreedResultItem

from fastapi import HTTPException

logger = logging.getLogger(__name__)

_CALLBACK_URL = os.getenv(
    "BREED_CALLBACK_URL",
    "https://escapable-equal-dispute.ngrok-free.dev/api/rescue/breed/callback",
)
_CALLBACK_TIMEOUT_SECONDS = float(os.getenv("BREED_CALLBACK_TIMEOUT_SECONDS", "15"))

_MAX_WORKERS = 8

# breed_traits.json에 없는 라벨의 한국어 표기
_SPECIAL_NAME_KO: Dict[str, str] = {
    MIXED_BREED_LABEL: MIXED_BREED_LABEL,  # "믹스견"
    "unknown": "알 수 없음",
}


# 이미지 분류 라벨 -> 한국어명 (breed_traits.json의 nameKo를 사용)
def _name_ko(label: str) -> str:
    return breed_name_ko(label) or _SPECIAL_NAME_KO.get(label, label)


# 이미지 URL 목록을 받아 각 견종 분류 결과를 반환 (순수 분석, 콜백 없음)
def analyze_breed_images(payload: BreedAnalysisRequest) -> BreedAnalysisResponse:
    items = payload.breeds

    if not payload.breeds:
        raise HTTPException(status_code=400, detail="분석할 이미지가 없습니다.")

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


# 분석 결과를 콜백 URL로 POST (Pydantic -> dict 변환 필수)
def post_breed_callback(data: BreedAnalysisResponse, url: str = _CALLBACK_URL) -> None:
    payload = data.model_dump(mode="json")
    with httpx.Client(timeout=_CALLBACK_TIMEOUT_SECONDS, follow_redirects=True) as client:
        resp = client.post(
            url,
            json=payload,
            headers={"ngrok-skip-browser-warning": "true"},
        )
        resp.raise_for_status()


# BackgroundTask용: 분석 후 콜백 전송, 실패해도 호출자(200)에는 영향 없음
def analyze_and_callback(payload: BreedAnalysisRequest, url: str = _CALLBACK_URL) -> None:
    try:
        data = analyze_breed_images(payload)
        post_breed_callback(data, url=url)

    except Exception:
        logger.exception("breed callback failed")
