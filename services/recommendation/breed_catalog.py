from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

import config  # noqa: F401  # 모듈 import 전에 .env 적용
from repositories.redis_client import redis_client
from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text

logger = logging.getLogger(__name__)

# 일반 백엔드 서버의 품종 DB 조회(GET) 엔드포인트.
# 배포/개발 환경에서 BACKEND_BREED_API_URL 을 넣으면 정해진 시각에 하루 1회 동기화된다.
# BACKEND_BREED_API_URL="http://localhost:8080/api/breeds"
BACKEND_BREED_API_URL = os.getenv("BACKEND_BREED_API_URL", "").strip()

# 품종 목록 API - 매일 아침 6시에 최신 견종 목록을 받아 Redis에 보관한다.
# 일반 백엔드의 품종 조회 엔드포인트로, ["말티즈", "푸들", ...] 형태의 배열을 준다.
# 실제 도메인은 api.dgsw-ix.com (dgsw-ix.com 에는 A 레코드가 없다).
RESCUE_API_BASE_URL = os.getenv(
    "RESCUE_API_BASE_URL", "https://api.dgsw-ix.com/api/searches/animals/breeds"
).strip()
# 품종 목록 API는 JWT 인증이 필요하다. /api/auth/login 으로 토큰을 발급받아 Bearer로 보낸다.
RESCUE_LOGIN_URL = os.getenv("RESCUE_LOGIN_URL", "https://api.dgsw-ix.com/api/auth/login").strip()
RESCUE_USERNAME = os.getenv("RESCUE_USERNAME", "kimjio").strip()
RESCUE_PASSWORD = os.getenv("RESCUE_PASSWORD", "qwer1234")
# 구출 DB 품종 목록을 보관하는 Redis 키. TTL은 두지 않는다(영구 보관, 매일 갱신).
RESCUE_BREEDS_REDIS_KEY = os.getenv("RESCUE_BREEDS_REDIS_KEY", "rescue:breeds:catalog")
# 구출 DB 동기화 시각(로컬 시간, 0~23). 기본값은 아침 6시.
RESCUE_SYNC_HOUR = int(os.getenv("RESCUE_SYNC_HOUR", "6"))
RESCUE_SYNC_TIMEOUT_SECONDS = float(os.getenv("RESCUE_SYNC_TIMEOUT_SECONDS", "10"))
# 조회에 실패했을 때 다시 시도하기까지의 간격(초).
RESCUE_SYNC_RETRY_SECONDS = int(os.getenv("RESCUE_SYNC_RETRY_SECONDS", "600"))

# 하루 한 번 품종 DB를 갱신하는 시각(로컬 시간, 0~23). 기본값은 오전 5시.
BREED_SYNC_HOUR = int(os.getenv("BREED_SYNC_HOUR", "5"))
# 서버 시작 시 breed.json이 오래됐으면 즉시 한 번 갱신하는 최대 간격(초).
BREED_SYNC_INTERVAL_SECONDS = int(os.getenv("BREED_SYNC_INTERVAL_SECONDS", str(24 * 3600)))
BREED_SYNC_TIMEOUT_SECONDS = float(os.getenv("BREED_SYNC_TIMEOUT_SECONDS", "10"))
# breed.json이 없거나 오래됐을 때(시작 시 조회 실패 포함) 재시도하기까지의 간격(초).
BREED_SYNC_RETRY_SECONDS = int(os.getenv("BREED_SYNC_RETRY_SECONDS", "300"))
BREED_SYNC_ENABLED = os.getenv("BREED_SYNC_ENABLED", "true").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

# 동기화 결과를 저장하는 파일. 백엔드 품종 DB 이름만 담는다.
BREED_CATALOG_PATH = Path(__file__).with_name("breed.json")

LLM = create_llm(300)

SYSTEM_PROMPT = json_text({
    "role": "견종 명칭 매칭 전문가",
    "task": (
        "AI가 추천한 견종 이름과 품종 DB(구출 DB/일반 백엔드)에 저장된 이름 목록을 "
        "비교해, 가장 같은 견종 하나를 고른다."
    ),
    "rules": [
        "breedNames 목록에 있는 문자열을 글자 그대로 골라야 한다.",
        "목록에 없는 이름을 만들거나 영문/한글 표기를 새로 번역하지 않는다.",
        "이름이 완전히 같지 않아도 같은 견종을 가리키는 가장 가까운 항목을 고른다.",
        "설명 없이 outputFormat의 JSON 객체만 출력한다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {"breed": "골든 리트리버"},
        "keys": {
            "breed": "breedNames 중 하나 (글자 그대로)",
        },
    },
})

_BREED_NAME_KEYS = (
    # 구출 DB(AnimalBreedResponse)는 {"number": "...", "breed": "..."} 형태다.
    "breed",
    "name",
    "breedName",
    "breed_name",
    "nameKo",
    "name_ko",
    "koreanName",
    "korean_name",
    "breedNm",
    "breed_nm",
    "nm",
)
_BREED_ID_KEYS = ("id", "breedId", "breed_id")
_LIST_KEYS = ("breeds", "items", "content", "data", "list", "result", "results")


def breed_sync_configured() -> bool:
    """백엔드 품종 DB URL이 설정됐는지. 미설정이면 동기화를 건너뛴다."""
    return bool(BACKEND_BREED_API_URL)


def rescue_sync_configured() -> bool:
    """구출 DB URL이 설정됐는지. 미설정이면 동기화를 건너뛴다."""
    return bool(RESCUE_API_BASE_URL)


# /api/auth/login 으로 JWT(accessToken)를 발급받는다. 토큰 수명이 짧아 동기화마다 새로 받는다.
async def _rescue_access_token(client: httpx.AsyncClient) -> str:
    response = await client.post(
        RESCUE_LOGIN_URL,
        json={"username": RESCUE_USERNAME, "password": RESCUE_PASSWORD},
        headers={"Accept": "application/json"},
    )
    if response.status_code in (401, 403):
        raise ValueError(
            f"품종 목록 API 로그인 실패({response.status_code}) - "
            f"RESCUE_USERNAME/RESCUE_PASSWORD를 확인하세요: {RESCUE_LOGIN_URL} "
            f"응답: {response.text[:200]!r}"
        )
    response.raise_for_status()

    try:
        token = str((response.json() or {}).get("accessToken") or "").strip()
    except ValueError:
        token = ""
    if not token:
        raise ValueError(f"로그인 응답에 accessToken이 없습니다: {RESCUE_LOGIN_URL}")
    return token


def _normalize_name(value: Any) -> str:
    return "".join(str(value or "").lower().split()).replace("_", "").replace("-", "")


# 품종 추천 이름으로 쓰면 안 되는 자리표시자 값
_EXCLUDED_BREED_NAMES = {
    "없음", "없습니다", "알수없음", "unknown", "none", "null", "na", "n/a",
    "mixed", "mixedbreed", "mix",
}


# 품종 DB 목록에서 실제 견종명으로 쓸 수 있는 이름인지 확인한다.
def _is_recommendable_breed_name(value: Any) -> bool:
    normalized = _normalize_name(value)
    if not normalized:
        return False
    if "없음" in normalized or "믹스" in normalized:
        return False
    return normalized not in _EXCLUDED_BREED_NAMES


# 백엔드 응답이 list / {"breeds": [...]} / {"data": {"content": [...]}} 어느 형태여도
# 품종 목록을 꺼낸다.
def _list_payload(payload: Any) -> Optional[List[Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in _LIST_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                nested = _list_payload(value)
                if nested is not None:
                    return nested
    return None


def _entry_from_item(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, str):
        name = item.strip()
        return {"name": name} if name else None

    if not isinstance(item, dict):
        return None

    name = ""
    for key in _BREED_NAME_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            break
    if not name:
        return None

    entry: Dict[str, Any] = {"name": name}
    for key in _BREED_ID_KEYS:
        value = item.get(key)
        if value is not None:
            entry["id"] = value
            break
    return entry


# 백엔드 품종 DB 응답 -> [{"id": ..., "name": "..."}]
def extract_breed_entries(payload: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for item in _list_payload(payload) or []:
        entry = _entry_from_item(item)
        if entry is None:
            continue
        normalized = _normalize_name(entry["name"])
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        entries.append(entry)

    return entries


# breed.json 로드. 파일이 없거나 깨졌으면 None.
def load_breed_catalog(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    catalog_path = path or BREED_CATALOG_PATH
    try:
        with catalog_path.open(encoding="utf-8") as f:
            payload = json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        logger.warning(
            "[breed_catalog] breed.json 로드 실패: %s: %s", type(e).__name__, e
        )
        return None

    entries = extract_breed_entries(payload)
    updated_at = payload.get("updated_at") if isinstance(payload, dict) else None
    return {"updated_at": updated_at, "breeds": entries}


def save_breed_catalog(
    entries: List[Dict[str, Any]],
    path: Optional[Path] = None,
) -> None:
    catalog_path = path or BREED_CATALOG_PATH
    body = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": BACKEND_BREED_API_URL or None,
        "breeds": entries,
    }

    # 조회/동기화가 동시에 실행돼도 반쯤 쓰인 JSON이 남지 않게 임시 파일 후 교체한다.
    tmp_path = catalog_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, catalog_path)


def breed_names(catalog: Optional[Dict[str, Any]] = None) -> List[str]:
    if catalog is None:
        catalog = load_breed_catalog()
    if not catalog:
        return []

    names: List[str] = []
    for entry in catalog.get("breeds", []):
        name = entry.get("name") if isinstance(entry, dict) else entry
        if isinstance(name, str) and name.strip() and _is_recommendable_breed_name(name):
            names.append(name.strip())
    return names


# ---------------------------------------------------------------------------
# 일반 백엔드 품종 목록(api.dgsw-ix.com/api/searches/animals/breeds) -> Redis (TTL 없이 영구 보관)
# ---------------------------------------------------------------------------
async def fetch_rescue_breeds() -> List[str]:
    """백엔드에서 견종 이름만 조회해 Redis에 저장하고, 저장한 이름 목록을 돌려준다.

    응답은 ["말티즈", "골든 리트리버", ...] 같은 배열(또는 {"breed"/"name": ...} 객체 배열)이며,
    견종명만 뽑아 중복을 제거해 저장한다.
    TTL은 두지 않고 매일 아침 RESCUE_SYNC_HOUR(기본 6시)에 갱신한다.
    """
    if not rescue_sync_configured():
        raise ValueError(
            "RESCUE_API_BASE_URL이 설정되지 않았습니다. 구출 DB 견종 조회 주소를 넣어주세요."
        )

    async with httpx.AsyncClient(
        timeout=RESCUE_SYNC_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        token = await _rescue_access_token(client)
        response = await client.get(
            RESCUE_API_BASE_URL,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )

    if response.status_code in (401, 403):
        raise ValueError(
            f"품종 목록 API가 인증을 요구합니다({response.status_code}): "
            f"{RESCUE_API_BASE_URL} 응답: {response.text[:200]!r}"
        )
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as e:
        raise ValueError(
            f"구출 DB 응답이 JSON이 아닙니다({RESCUE_API_BASE_URL}). "
            f"주소가 맞는지 확인하세요. 응답 앞부분: {response.text[:120]!r}"
        ) from e

    # 응답 배열 -> ["말티즈", "골든 리트리버", ...] (중복 제거)
    names = [entry["name"] for entry in extract_breed_entries(payload)]
    if not names:
        raise ValueError(
            f"구출 DB 응답에서 견종 이름을 찾지 못했습니다: {RESCUE_API_BASE_URL}"
        )

    body = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": RESCUE_API_BASE_URL,
        "breeds": names,
    }
    # ex=None -> TTL 미설정. 최신 목록을 계속 덮어쓰며 보관한다.
    await redis_client.set(
        RESCUE_BREEDS_REDIS_KEY,
        json.dumps(body, ensure_ascii=False),
    )

    logger.info(
        "[rescue_catalog] 구출 DB에서 %d종 조회 후 Redis에 저장 완료 (%s)",
        len(names),
        RESCUE_BREEDS_REDIS_KEY,
    )
    return names


# Redis에 저장된 구출 DB 품종 목록. 아직 없거나 Redis 오류면 None.
async def load_rescue_breeds_from_redis() -> Optional[Dict[str, Any]]:
    try:
        raw = await redis_client.get(RESCUE_BREEDS_REDIS_KEY)
    except Exception as e:
        logger.warning(
            "[rescue_catalog] Redis 품종 목록 조회 실패: %s: %s", type(e).__name__, e
        )
        return None

    if not raw:
        return None

    try:
        catalog = json.loads(raw)
    except Exception as e:
        logger.warning(
            "[rescue_catalog] Redis 품종 목록 파싱 실패: %s: %s", type(e).__name__, e
        )
        return None

    return catalog if isinstance(catalog, dict) else None


# 매일 아침 RESCUE_SYNC_HOUR 시각에 구출 DB를 조회해 Redis를 갱신하는 루프.
# Redis가 비어 있으면 다음 정각까지 기다리지 않고 시작하자마자 한 번 받아온다.
async def rescue_breed_sync_loop() -> None:
    # Redis가 비어 있으면 시작하자마자 한 번 받아온다. 실패하면 다음 정각(6시)까지
    # 하루를 기다리지 않고 RESCUE_SYNC_RETRY_SECONDS 간격으로 성공할 때까지 재시도한다.
    if await load_rescue_breeds_from_redis() is None:
        while True:
            try:
                await fetch_rescue_breeds()
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "[rescue_catalog] 구출 DB 조회 실패(%s, %d초 후 재시도): %s: %s",
                    RESCUE_API_BASE_URL,
                    RESCUE_SYNC_RETRY_SECONDS,
                    type(e).__name__,
                    e,
                )
                await asyncio.sleep(RESCUE_SYNC_RETRY_SECONDS)

    while True:
        await asyncio.sleep(seconds_until_next_sync(RESCUE_SYNC_HOUR))

        while True:
            try:
                await fetch_rescue_breeds()
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "[rescue_catalog] 구출 DB 동기화 실패(%s, %d초 후 재시도): %s: %s",
                    RESCUE_API_BASE_URL,
                    RESCUE_SYNC_RETRY_SECONDS,
                    type(e).__name__,
                    e,
                )
                await asyncio.sleep(RESCUE_SYNC_RETRY_SECONDS)


# ---------------------------------------------------------------------------
# ChatGPT로 추천 견종을 품종 DB 목록과 매칭
# ---------------------------------------------------------------------------
# 구출 DB(Redis) 목록을 우선 사용하고, 없으면 breed.json 목록으로 비교한다.
async def compare_breeds_with_chatgpt(
    recommended_breed: str,
    catalog: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """ChatGPT API로 추천 견종명을 품종 DB(기본: Redis 저장 목록)의 이름 중 하나로 맞춘다.

    정확히 같은 이름이면 LLM을 부르지 않고, 비슷한 이름이면 LLM이 목록 안에서 하나를
    고른다. LLM을 쓸 수 없으면 부분 문자열 매칭으로 떨어진다. 못 찾으면 None.
    """
    name = (recommended_breed or "").strip()
    if not name:
        return None

    if catalog is None:
        catalog = await load_rescue_breeds_from_redis()

    names = breed_names(catalog)
    if not names:
        return None

    exact = _match_exact(name, names)
    if exact is not None:
        return exact

    try:
        response = await LLM.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text({
                "recommendedBreed": name,
                "breedNames": names,
            })),
        ])
        data = extract_json(response.content)
        picked = _match_exact(str(data.get("breed") or ""), names)
        if picked is not None:
            return picked
        logger.warning(
            "[breed_catalog] LLM이 품종 DB 목록 밖의 이름을 반환: %r", data.get("breed")
        )
    except Exception as e:
        logger.warning(
            "[breed_catalog] 견종명 매칭 LLM 실패, 이름 기반 매칭 사용: %s: %s",
            type(e).__name__,
            e,
        )

    return _match_contained(name, names)


# ---------------------------------------------------------------------------
# 일반 백엔드 품종 DB(breed.json) 동기화
# ---------------------------------------------------------------------------
async def fetch_backend_breeds() -> List[Dict[str, Any]]:
    if not breed_sync_configured():
        raise ValueError(
            "BACKEND_BREED_API_URL이 설정되지 않았습니다. 백엔드 품종 DB 주소를 넣어주세요."
        )

    async with httpx.AsyncClient(
        timeout=BREED_SYNC_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        response = await client.get(
            BACKEND_BREED_API_URL,
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()

    entries = extract_breed_entries(payload)
    if not entries:
        raise ValueError(
            f"백엔드 품종 DB 응답에서 품종 목록을 찾지 못했습니다: {BACKEND_BREED_API_URL}"
        )
    return entries


async def sync_breed_catalog(path: Optional[Path] = None) -> int:
    entries = await fetch_backend_breeds()
    save_breed_catalog(entries, path)
    logger.info(
        "[breed_catalog] 품종 DB 동기화 완료: %d종 (%s)",
        len(entries),
        BACKEND_BREED_API_URL,
    )
    return len(entries)


# breed.json이 최신이면 True. 파일이 없거나 오래됐으면 False.
def breed_catalog_fresh(
    path: Optional[Path] = None,
    max_age_seconds: int = BREED_SYNC_INTERVAL_SECONDS,
) -> bool:
    catalog_path = path or BREED_CATALOG_PATH
    try:
        age = time.time() - catalog_path.stat().st_mtime
    except OSError:
        return False
    return age < max_age_seconds


# breed.json이 없거나 오래됐을 때만 백엔드 DB를 조회한다.
async def sync_breed_catalog_if_stale(
    path: Optional[Path] = None,
    max_age_seconds: int = BREED_SYNC_INTERVAL_SECONDS,
) -> Optional[int]:
    if not breed_sync_configured():
        return None
    if breed_catalog_fresh(path, max_age_seconds):
        return None
    return await sync_breed_catalog(path or BREED_CATALOG_PATH)


# 다음 동기화 시각(매일 hour시)까지 남은 초.
def seconds_until_next_sync(
    hour: int = BREED_SYNC_HOUR,
    now: Optional[datetime] = None,
) -> float:
    current = (now or datetime.now()).astimezone()
    target = current.replace(hour=hour, minute=0, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return (target - current).total_seconds()


# 매일 오전(BREED_SYNC_HOUR) 시각에 백엔드 품종 DB를 조회해 breed.json을 갱신한다.
# breed.json이 아직 없거나 오래된 동안에는 BREED_SYNC_RETRY_SECONDS 간격으로 재시도해서,
# 시작 시 조회에 실패해도 다음 정각까지 기다리지 않고 목록을 확보한다.
async def breed_sync_loop() -> None:
    while True:
        if breed_catalog_fresh():
            await asyncio.sleep(seconds_until_next_sync())
        else:
            await asyncio.sleep(BREED_SYNC_RETRY_SECONDS)

        try:
            await sync_breed_catalog()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(
                "[breed_catalog] 품종 DB 동기화 실패(%d초 후 재시도): %s: %s",
                BREED_SYNC_RETRY_SECONDS,
                type(e).__name__,
                e,
            )


def _match_exact(value: str, names: List[str]) -> Optional[str]:
    requested = _normalize_name(value)
    if not requested:
        return None
    for name in names:
        if _normalize_name(name) == requested:
            return name
    return None


def _match_contained(value: str, names: List[str]) -> Optional[str]:
    requested = _normalize_name(value)
    if not requested:
        return None
    for name in names:
        normalized = _normalize_name(name)
        if normalized and (normalized in requested or requested in normalized):
            return name
    return None


# breed_traits.json에서 고른 한국어명 -> 품종 DB 이름.
# 1) 구출 DB(Redis) 목록을 우선 쓰고, 없으면 breed.json 목록을 쓴다.
# 2) 정확히 같은 이름이면 LLM 없이 그대로 쓴다.
# 3) 아니면 ChatGPT가 목록에서 가장 비슷한 하나를 고른다.
# 4) LLM을 쓸 수 없으면 부분 문자열 매칭, 그것도 없으면 원래 이름을 유지한다.
async def map_to_backend_breed(
    recommended: str,
    catalog: Optional[Dict[str, Any]] = None,
) -> str:
    name = (recommended or "").strip()
    if not name:
        return name

    if catalog is None:
        catalog = await load_rescue_breeds_from_redis()
        if not catalog:
            catalog = load_breed_catalog()

    if not breed_names(catalog):
        return name

    matched = await compare_breeds_with_chatgpt(name, catalog)
    return matched or name
