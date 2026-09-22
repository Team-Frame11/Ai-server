from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ai.llm_output import json_text

# 같은 패키지(preference_matching)의 특성표/가중치/유사도 계산 함수를 재사용한다.
from ai.recommendation.preference_matching import (
    BREEDS,
    SIZE_PREFERENCE_MAP,
    SPACE_ANSWER_MAP,
    WEIGHTS,
    PreferenceValidationError,
    _affection_fit,
    _barking_fit,
    _energy_fit,
    _shedding_fit,
    validate_preference_answers,
)

# 특성표에는 없지만 사용자들이 자주 쓰는 견종 별칭 -> 특성표 label 매핑
BREED_ALIAS: Dict[str, str] = {
    "요크셔테리어": "toy_terrier",
    "요크셔": "toy_terrier",
    "미니어처슈나우저": "miniature_schnauzer",
    "잭러셀테리어": "border_terrier",
    "포인터": "german_short-haired_pointer",
    "그레이하운드": "italian_greyhound",
    "시바": "shiba",  # 아래 _EXTRA_BREEDS에 특성 정의
    "시바견": "shiba",
    "웰시코기": "pembroke",
    "카디건코기": "cardigan",
    "비숑": "bichon",  # 아래 _EXTRA_BREEDS에 특성 정의
    "비숑프리제": "bichon",
}

# 특성표(BREEDS)에 없는 한국에서 흔한 견종의 특성 (동일한 0~5 스케일)
_EXTRA_BREEDS: List[Dict[str, Any]] = [
    {"label": "bichon", "nameKo": "비숑프리제", "shedding": 1, "energy": 3, "barking": 3, "affection": "skinship", "space": 1, "size": "small", "weightKg": 5},
    {"label": "shiba", "nameKo": "시바견", "shedding": 4, "energy": 4, "barking": 2, "affection": "independent", "space": 2, "size": "medium", "weightKg": 9},
    {"label": "sapsaree", "nameKo": "삽살개", "shedding": 4, "energy": 3, "barking": 3, "affection": "skinship", "space": 3, "size": "medium", "weightKg": 22},
    {"label": "jindo", "nameKo": "진돗개", "shedding": 4, "energy": 5, "barking": 3, "affection": "independent", "space": 4, "size": "large", "weightKg": 18},
]

# (특성표 + 보조 특성) 통합 조회용: label -> 특성 딕셔너리
BREED_BY_LABEL: Dict[str, Dict[str, Any]] = {b["label"]: b for b in BREEDS}
for _extra in _EXTRA_BREEDS:
    BREED_BY_LABEL.setdefault(_extra["label"], _extra)

# 한글 견종명 -> label 역방향 조회 (공백 제거 후 비교)
_NAMEKO_TO_LABEL: Dict[str, str] = {}
for _b in BREED_BY_LABEL.values():
    _NAMEKO_TO_LABEL[_b["nameKo"].replace(" ", "")] = _b["label"]
    _NAMEKO_TO_LABEL[_b["label"].replace("_", "").replace("-", "")] = _b["label"]

# 영문 라벨의 한글 표기 몇 가지 (보호소가 쓰는 표기 편차 흡수)
_EXTRA_NAME_ALIASES: Dict[str, str] = {
    "골든리트리버": "golden_retriever",
    "래브라도리트리버": "labrador_retriever",
    "랩라도": "labrador_retriever",
    "리트리버": "labrador_retriever",
    "저먼셰퍼드": "german_shepherd",
    "셰퍼드": "german_shepherd",
    "제르만세퍼드": "german_shepherd",
    "푸들": "miniature_poodle",
    "스탠다드푸들": "standard_poodle",
    "토이푸들": "toy_poodle",
    "말티즈": "maltese_dog",
    "치와와": "chihuahua",
    "시츄": "shih-tzu",
    "시바이누": "shiba",
    "허스키": "siberian_husky",
    "사모예드": "samoyed",
    "리트리버(믹스)": "labrador_retriever",
}

_MIXED_KEYWORDS = ("믹스", "믹스견", "혼종", "mix", "mixed", "잡종", "기타")


def _normalize(text: str) -> str:
    # 비교용 정규화: 공백/밑줄/하이픈 제거 + 소문자
    return re.sub(r"[\s_\-()]", "", str(text)).lower()


def find_breed_trait(breed_text: str) -> Optional[Dict[str, Any]]:
    # 유기견의 견종 문자열을 견종 특성(label 딕셔너리)과 연결
    raw = str(breed_text or "").strip()
    if not raw:
        return None

    norm = _normalize(raw)

    # 믹스견 키워드가 있으면 제거하고 남은 품종명으로 다시 시도
    mixed = any(k in norm for k in _MIXED_KEYWORDS)
    if mixed:
        cleaned = re.sub("|".join(map(re.escape, _MIXED_KEYWORDS)), "", raw, flags=re.IGNORECASE)
        cleaned = cleaned.strip()
        if cleaned:
            trait = find_breed_trait(cleaned)
            if trait is not None:
                return trait
        return None  # "믹스"만 있는 경우 등

    # 별칭 표
    alias = BREED_ALIAS.get(raw) or _EXTRA_NAME_ALIASES.get(raw)
    if alias and alias in BREED_BY_LABEL:
        return BREED_BY_LABEL[alias]

    # 한글명 / 영문 라벨 정확 일치
    direct = _NAMEKO_TO_LABEL.get(norm)
    if direct and direct in BREED_BY_LABEL:
        return BREED_BY_LABEL[direct]

    # 부분 일치 (예: "golden retriever 3살" 같은 문자열 대응)
    for label, trait in BREED_BY_LABEL.items():
        if norm and (norm in _normalize(label) or _normalize(trait["nameKo"]) in norm):
            return trait

    return None


def _trait_from_animal(animal: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    trait = find_breed_trait(getattr(animal, "breed", ""))
    if trait is not None:
        return trait, "breed"

    # 견종 문자열로 못 찾으면 몸무게로 크기만 추정한 가상 특성을 만듬
    weight = float(getattr(animal, "weight", 0) or 0)
    if 0 < weight < 10:
        size, space = "small", 1
    elif weight <= 25:
        size, space = "medium", 3
    else:
        size, space = "large", 5
    return {
        "label": "unknown",
        "nameKo": str(getattr(animal, "breed", "") or "믹스견"),
        "shedding": 3, "energy": 3, "barking": 3, "affection": "moderate",
        "space": space, "size": size,
    }, "weight"


def score_animal(animal: Any, answers: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # 유기견 1마리에 대해 PREF 답변 기반 적합도 점수를 계산
    trait, matched_by = _trait_from_animal(animal)

    allowed_sizes = SIZE_PREFERENCE_MAP[answers["preferredSize"]]
    max_space = SPACE_ANSWER_MAP[answers["livingSpace"]]

    if trait["size"] not in allowed_sizes:
        return None
    if trait["space"] > max_space:
        return None

    parts: List[Tuple[float, int]] = [
        (_shedding_fit(answers["sheddingTolerance"], trait["shedding"]), WEIGHTS["shedding"]),
        (_energy_fit(answers["activityPreference"], trait["energy"]), WEIGHTS["energy"]),
        (_barking_fit(answers["noiseSensitivity"], trait["barking"]), WEIGHTS["barking"]),
        (_affection_fit(answers["affectionStyle"], trait["affection"]), WEIGHTS["affection"]),
    ]
    total_weight = sum(w for _, w in parts)
    score = round(sum(v * w for v, w in parts) / total_weight, 1)

    return {
        "animal_id": int(getattr(animal, "id")),
        "breed": str(getattr(animal, "breed", "")),
        "nameKo": trait["nameKo"],
        "matchedBreedLabel": trait["label"],
        "matchedBy": matched_by,
        "matchScore": score,
        "traits": {
            "shedding": trait["shedding"],
            "energy": trait["energy"],
            "barking": trait["barking"],
            "affection": trait["affection"],
            "size": trait["size"],
            "space": trait["space"],
        },
    }


def rank_animals(animals: List[Any], answers: Dict[str, Any], top_n: int = 5) -> List[Dict[str, Any]]:
    # 유기견 전체를 점수순으로 정렬해 상위 top_n개를 반환
    validate_preference_answers(answers)

    scored: List[Dict[str, Any]] = []
    for animal in animals:
        result = score_animal(animal, answers)
        if result is not None:
            scored.append(result)

    scored.sort(key=lambda x: x["matchScore"], reverse=True)
    return scored[:top_n]


def build_llm_context(
    animals: List[Any],
    answers: Dict[str, Any],
    ranked: List[Dict[str, Any]],
    top_n: int = 5,
) -> str:
    # LLM에게 넘길 JSON 문자열. 사용자 선호 + 유기견 후보 목록 + 하드 제약
    from ai.recommendation.answer_labels import preference_answers_object

    by_id = {int(getattr(a, "id")): a for a in animals}

    candidates: List[Dict[str, Any]] = []
    for r in ranked:
        animal = by_id.get(r["animal_id"])
        candidates.append({
            "animalId": r["animal_id"],
            "breed": r["breed"],
            "nameKo": r["nameKo"],
            "matchScore": r["matchScore"],
            "traits": {
                "shedding": f"{r['traits']['shedding']}/5",
                "energy": f"{r['traits']['energy']}/5",
                "barking": f"{r['traits']['barking']}/5",
                "affection": r["traits"]["affection"],
                "size": r["traits"]["size"],
            },
            "profile": {
                "gender": getattr(animal, "gender", None),
                "age": getattr(animal, "age", None),
                "weightKg": getattr(animal, "weight", None),
                "neutering": getattr(animal, "neutering", None),
                "imgUrl": getattr(animal, "img_url", None),
            } if animal is not None else {},
        })

    return json_text({
        "userPreference": preference_answers_object(answers)["preference"],
        "candidates": candidates,
        "hardConstraints": {
            "preferredSize": answers["preferredSize"],
            "livingSpace": answers["livingSpace"],
            "note": "이 제약을 어기는 유기견은 추천 금지. candidates에 있는 유기견만 추천한다.",
        },
    })

__all__ = [
    "BREED_BY_LABEL",
    "PreferenceValidationError",
    "build_llm_context",
    "find_breed_trait",
    "rank_animals",
    "score_animal",
]