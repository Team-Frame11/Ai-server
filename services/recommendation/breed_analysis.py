from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import httpx

import config  # noqa: F401  # 모듈 import 전에 .env 적용
from services.llm.image_classifier import MIXED_BREED_LABEL, analyze_breeds_from_urls
from services.recommendation.preference_matching import breed_name_ko
from schemas.breed import BreedAnalysisRequest, BreedAnalysisResponse, BreedResultItem

from fastapi import HTTPException

logger = logging.getLogger(__name__)

# 결과를 돌려줄 일반 백엔드 콜백 주소.
# 예전 기본값(ngrok 임시 터널)은 터널이 꺼지면 결과가 조용히 사라지므로 기본값을 두지 않는다.
# BREED_CALLBACK_URL이 없으면 분석 결과를 보내지 못하고 그 사실을 명확히 남긴다.
_CALLBACK_URL = os.getenv("BREED_CALLBACK_URL", "").strip()
_CALLBACK_TIMEOUT_SECONDS = float(os.getenv("BREED_CALLBACK_TIMEOUT_SECONDS", "15"))

# 콜백 재시도 횟수. 네트워크 오류/5xx/429만 재시도하고, 401/403은 설정 문제라 즉시 실패시킨다.
_CALLBACK_MAX_ATTEMPTS = max(1, int(os.getenv("BREED_CALLBACK_MAX_ATTEMPTS", "3")))
_CALLBACK_RETRY_BACKOFF_SECONDS = float(os.getenv("BREED_CALLBACK_RETRY_BACKOFF_SECONDS", "2"))

# 콜백은 일반 백엔드의 JWT 인증 엔드포인트다. 토큰이 없으면 401로 결과가 버려진다.
# 1) BREED_CALLBACK_TOKEN 이 있으면 그대로 쓴다(서비스 계정 토큰).
# 2) 없으면 품종 목록 동기화와 같은 계정으로 로그인해 accessToken을 발급받아 쓴다.
_CALLBACK_TOKEN = os.getenv("BREED_CALLBACK_TOKEN", "").strip()
_CALLBACK_LOGIN_URL = os.getenv("RESCUE_LOGIN_URL", "https://api.dgsw-ix.com/api/auth/login").strip()
_CALLBACK_USERNAME = os.getenv("RESCUE_USERNAME", "kimjio").strip()
_CALLBACK_PASSWORD = os.getenv("RESCUE_PASSWORD", "qwer1234")
# JWT에서 exp를 읽지 못했을 때만 쓰는 토큰 재사용 시간(초).
_CALLBACK_TOKEN_TTL_SECONDS = float(os.getenv("BREED_CALLBACK_TOKEN_TTL_SECONDS", "600"))

_cached_token = ""
_cached_token_expires_at = 0.0
_token_lock = threading.Lock()

_MAX_WORKERS = 8

# breed_traits.json에 없는 라벨의 한국어 표기
_SPECIAL_NAME_KO: Dict[str, str] = {
    MIXED_BREED_LABEL: MIXED_BREED_LABEL,  # "믹스견"
    "unknown": "알 수 없음",
}


# 이미지 분류 라벨 -> 한국어명 (breed_traits.json의 nameKo를 사용)
def _name_ko(label: str) -> str:
    return breed_name_ko(label) or _SPECIAL_NAME_KO.get(label, label)


# 콜백 설정 상태. 배포 환경에서 /api/ai/breed/model/status로 한 번에 확인한다.
def callback_status() -> Dict[str, Any]:
    return {
        "url_configured": bool(_CALLBACK_URL),
        "url": _CALLBACK_URL or None,
        "auth": "static-token" if _CALLBACK_TOKEN else "login",
        "login_url": None if _CALLBACK_TOKEN else _CALLBACK_LOGIN_URL,
        "max_attempts": _CALLBACK_MAX_ATTEMPTS,
    }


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


# JWT의 exp를 (서명 검증 없이) 읽어 만료 30초 전 시각을 반환한다. 읽지 못하면 0.
def _jwt_expires_at(token: str) -> float:
    try:
        encoded = token.split(".")[1]
        encoded += "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(encoded))
        return float(payload.get("exp", 0)) - 30.0
    except Exception:
        return 0.0


# 콜백용 accessToken. 설정된 토큰이 있으면 그대로, 없으면 로그인해서 발급받는다.
def _access_token(force_refresh: bool = False) -> str:
    global _cached_token, _cached_token_expires_at

    if _CALLBACK_TOKEN:
        return _CALLBACK_TOKEN

    if not force_refresh and _cached_token and time.time() < _cached_token_expires_at:
        return _cached_token

    with _token_lock:
        if not force_refresh and _cached_token and time.time() < _cached_token_expires_at:
            return _cached_token

        with httpx.Client(timeout=_CALLBACK_TIMEOUT_SECONDS, follow_redirects=True) as client:
            resp = client.post(
                _CALLBACK_LOGIN_URL,
                json={"username": _CALLBACK_USERNAME, "password": _CALLBACK_PASSWORD},
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            token = str((resp.json() or {}).get("accessToken") or "").strip()

        if not token:
            raise ValueError(f"로그인 응답에 accessToken이 없습니다: {_CALLBACK_LOGIN_URL}")

        _cached_token = token
        # 토큰 수명이 짧으므로(약 15분) 응답의 exp를 그대로 따른다.
        expires_at = _jwt_expires_at(token)
        _cached_token_expires_at = (
            expires_at if expires_at > time.time() else time.time() + _CALLBACK_TOKEN_TTL_SECONDS
        )
        return token


# 분석 결과를 콜백 URL로 POST (Pydantic -> dict 변환 필수)
def post_breed_callback(data: BreedAnalysisResponse, url: str = "") -> None:
    target = (url or _CALLBACK_URL).strip()
    if not target:
        raise RuntimeError(
            "BREED_CALLBACK_URL이 설정되지 않아 품종 분석 결과를 보낼 수 없습니다. "
            "일반 백엔드 콜백 주소(예: https://api.dgsw-ix.com/api/rescue/breed/callback)를 지정하세요."
        )

    payload = data.model_dump(mode="json")

    headers = {"ngrok-skip-browser-warning": "true"}
    try:
        headers["Authorization"] = f"Bearer {_access_token()}"
    except Exception as exc:
        # 토큰 없이도 열려 있는 콜백이면 보내본다.
        logger.warning("품종 콜백 토큰 발급 실패, 인증 없이 전송: %s: %s", type(exc).__name__, exc)

    last_error: Optional[Exception] = None

    for attempt in range(1, _CALLBACK_MAX_ATTEMPTS + 1):
        try:
            with httpx.Client(timeout=_CALLBACK_TIMEOUT_SECONDS, follow_redirects=True) as client:
                resp = client.post(target, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            last_error = exc
            logger.warning(
                "품종 콜백 전송 실패(%d/%d): %s: %s",
                attempt,
                _CALLBACK_MAX_ATTEMPTS,
                type(exc).__name__,
                exc,
            )
        else:
            if resp.status_code < 400:
                logger.info(
                    "품종 콜백 전송 성공: %s (%d건)",
                    target,
                    len(payload.get("breeds", [])),
                )
                return

            # 캐시된 토큰이 만료됐을 수 있으니 새로 발급해 한 번만 더 시도한다.
            if resp.status_code == 401 and not _CALLBACK_TOKEN and attempt == 1:
                try:
                    headers["Authorization"] = f"Bearer {_access_token(force_refresh=True)}"
                    logger.warning("품종 콜백 401 - 토큰을 재발급해 다시 시도합니다: %s", target)
                    continue
                except Exception as exc:
                    logger.error("품종 콜백 토큰 재발급 실패: %s: %s", type(exc).__name__, exc)

            if resp.status_code in (401, 403):
                logger.error(
                    "품종 콜백 인증/권한 실패: HTTP %s %s 응답=%r "
                    "(콜백은 JWT 인증 엔드포인트입니다. BREED_CALLBACK_TOKEN 또는 "
                    "RESCUE_USERNAME/RESCUE_PASSWORD 계정이 이 경로에 접근 가능한 권한인지 확인하세요)",
                    resp.status_code,
                    target,
                    resp.text[:300],
                )
                resp.raise_for_status()

            last_error = httpx.HTTPStatusError(
                f"HTTP {resp.status_code}", request=resp.request, response=resp
            )
            logger.warning(
                "품종 콜백이 거부되었습니다(%d/%d): HTTP %s %s 응답=%r",
                attempt,
                _CALLBACK_MAX_ATTEMPTS,
                resp.status_code,
                target,
                resp.text[:300],
            )

            # 429/5xx만 재시도 의미가 있다. 나머지 4xx는 같은 응답이 반복된다.
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()

        if attempt < _CALLBACK_MAX_ATTEMPTS:
            time.sleep(_CALLBACK_RETRY_BACKOFF_SECONDS * attempt)

    if last_error is not None:
        raise last_error


# BackgroundTask용: 분석 후 콜백 전송, 실패해도 호출자(200)에는 영향 없음
def analyze_and_callback(payload: BreedAnalysisRequest, url: str = "") -> None:
    try:
        data = analyze_breed_images(payload)
        post_breed_callback(data, url=url)

    except Exception:
        logger.exception(
            "breed callback failed (요청 %d건, 콜백 %s)",
            len(payload.breeds),
            (url or _CALLBACK_URL) or "<미설정>",
        )
