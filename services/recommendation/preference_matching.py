from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from services.llm.json_utils import json_text

# 견종 특성 테이블 로드
_TRAITS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "breed_traits.json")
with open(_TRAITS_PATH, encoding="utf-8") as _f:
    _TRAITS: Dict[str, Any] = json.load(_f)

BREEDS: List[Dict[str, Any]] = _TRAITS["breeds"]

# 견종 label -> 한국어명
NAME_KO_BY_LABEL: Dict[str, str] = {b["label"]: b["nameKo"] for b in BREEDS}


def breed_name_ko(label: str) -> Optional[str]:
    """견종 label의 한국어명을 돌려준다. 특성표에 없으면 None."""
    return NAME_KO_BY_LABEL.get(label)


# 질문 -> 견종 특성 매핑 및 가중치
WEIGHTS: Dict[str, int] = {
    "shedding": 20,   # Q1 털 빠짐
    "energy": 35,     # Q2 활동량
    "barking": 25,    # Q3 소리/울음 민감도
    "affection": 20,  # Q4 애정 표현 방식
}

# 선호 크기
SIZE_PREFERENCE_MAP: Dict[str, List[str]] = {
    "small": ["small"],
    "medium": ["small", "medium"],
    "large": ["medium", "large"],
    "any": ["small", "medium", "large"],
}

# 공간 답변 -> 견종 space 특성 허용 최대값
SPACE_ANSWER_MAP: Dict[str, int] = {
    "narrow": 1,
    "medium": 3,
    "large": 5,
}

# 애정 표현 선호
AFFECTION_MATCH_SCORE: Dict[str, Dict[str, int]] = {
    "skinship":    {"skinship": 100, "moderate": 55, "independent": 10},
    "moderate":    {"skinship": 55, "moderate": 100, "independent": 55},
    "independent": {"skinship": 10, "moderate": 55, "independent": 100},
}


def to_percent_5(x: int) -> float:
    return (x - 1) * 25


class PreferenceValidationError(ValueError):
    def __init__(self, message: str, field: Optional[str] = None, detail: Optional[dict] = None):
        super().__init__(message)
        self.field = field
        self.detail = detail

def _require(condition: bool, message: str, field: str, detail: dict) -> None:
    if not condition:
        raise PreferenceValidationError(message, field=field, detail=detail)

# 개별 유사도 계산
def _shedding_fit(answer: int, breed_shedding: int) -> float:
    tolerance = to_percent_5(answer)
    breed_level = breed_shedding / 5 * 100
    gap = max(0.0, breed_level - tolerance)
    return 100 - gap


def _energy_fit(answer: int, breed_energy: int) -> float:
    user_level = to_percent_5(answer)
    breed_level = breed_energy / 5 * 100
    return 100 - abs(user_level - breed_level)


def _barking_fit(answer: int, breed_barking: int) -> float:
    sensitivity = to_percent_5(answer)
    breed_noise = breed_barking / 5 * 100
    gap = max(0.0, breed_noise - (100 - sensitivity))
    return 100 - gap


def _affection_fit(answer: str, breed_affection: str) -> float:
    return float(AFFECTION_MATCH_SCORE.get(answer, {}).get(breed_affection, 50))


# 답변 검증
def validate_preference_answers(answers: Dict[str, Any]) -> Dict[str, Any]:
    _require(isinstance(answers, dict), "답변은 딕셔너리여야 합니다.", "answers", {})
    for key in ("sheddingTolerance", "activityPreference", "noiseSensitivity"):
        value = answers.get(key)
        # bool은 int의 하위 타입이라 명시적으로 제외한다.
        _require(isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 5,
                 f"{key} 값은 1~5 사이의 정수여야 합니다. 입력값: {value}", key,
                 {"value": value, "allowed_range": [1, 5]})
    for key, allowed in (
        ("affectionStyle", list(AFFECTION_MATCH_SCORE.keys())),
        ("livingSpace", list(SPACE_ANSWER_MAP.keys())),
        ("preferredSize", list(SIZE_PREFERENCE_MAP.keys())),
    ):
        value = answers.get(key)
        _require(value in allowed,
                 f"{key} 값은 {allowed} 중 하나여야 합니다. 입력값: {value}", key,
                 {"value": value, "allowed": allowed})
    return answers


# 견종 산출
def candidate_breeds(answers: Dict[str, Any]) -> List[Dict[str, Any]]:
    validate_preference_answers(answers)
    allowed_sizes = SIZE_PREFERENCE_MAP[answers["preferredSize"]]
    max_space = SPACE_ANSWER_MAP[answers["livingSpace"]]
    return [b for b in BREEDS
            if b["size"] in allowed_sizes and b["space"] <= max_space]


def score_breeds(
    answers: Dict[str, Any],
    top_n: int = 5,
    ignore_constraints: bool = False,
) -> List[Dict[str, Any]]:
    """후보 견종에 유사도 점수를 매겨 상위 top_n개를 반환한다 (LLM 컨텍스트용).

    ignore_constraints=True면 공간/크기 hard constraint를 무시하고 전체 특성표에서
    점수순으로 고른다. 어떤 경우에도 품종 하나는 반환하기 위한 최후 fallback용이다.
    """
    validate_preference_answers(answers)
    allowed_sizes = SIZE_PREFERENCE_MAP[answers["preferredSize"]]
    max_space = SPACE_ANSWER_MAP[answers["livingSpace"]]

    scored: List[Dict[str, Any]] = []
    for breed in BREEDS:
        if not ignore_constraints:
            if breed["size"] not in allowed_sizes:
                continue
            if breed["space"] > max_space:
                continue

        parts: List[tuple] = [
            (_shedding_fit(answers["sheddingTolerance"], breed["shedding"]), WEIGHTS["shedding"]),
            (_energy_fit(answers["activityPreference"], breed["energy"]), WEIGHTS["energy"]),
            (_barking_fit(answers["noiseSensitivity"], breed["barking"]), WEIGHTS["barking"]),
            (_affection_fit(answers["affectionStyle"], breed["affection"]), WEIGHTS["affection"]),
        ]
        total_weight = sum(w for _, w in parts)
        score = round(sum(v * w for v, w in parts) / total_weight, 1)

        scored.append({
            "breed": breed["label"],
            "nameKo": breed["nameKo"],
            "size": breed["size"],
            "weightKg": breed["weightKg"],
            "matchScore": score,
            "traits": {
                "shedding": breed["shedding"],
                "energy": breed["energy"],
                "barking": breed["barking"],
                "affection": breed["affection"],
            },
        })

    scored.sort(key=lambda x: x["matchScore"], reverse=True)
    return scored[:top_n]


# PREF 답변만으로 알고리즘 1순위 견종을 고른다 (LLM 미사용).
# 반환: score_breeds 항목 1개 (breed / nameKo / size / matchScore / traits)
def recommend_top_breed(answers: Dict[str, Any]) -> Dict[str, Any]:
    top = score_breeds(answers, top_n=1)
    if not top:
        raise PreferenceValidationError(
            "선호 조건(공간/크기)에 맞는 견종 후보가 없습니다.",
            field="livingSpace",
        )
    return top[0]


# PREF 답변으로 계산한 최우선 견종 적합도(0~100). 후보가 없으면 0.
def preference_fit_score(answers: Dict[str, Any]) -> int:
    top = score_breeds(answers, top_n=1)
    if not top:
        return 0
    return int(round(top[0]["matchScore"]))

# LLM에게 넘길 프롬프트
def build_llm_context(answers: Dict[str, Any], top_n: int = 5) -> str:
    from services.recommendation.answer_labels import preference_answers_object

    candidates = score_breeds(answers, top_n=top_n)
    return json_text({
        "userPreference": preference_answers_object(answers)["preference"],
        "candidates": [
            {
                "breed": c["breed"],
                "nameKo": c["nameKo"],
                "matchScore": c["matchScore"],
                "traits": {
                    "shedding": f"{c['traits']['shedding']}/5",
                    "energy": f"{c['traits']['energy']}/5",
                    "barking": f"{c['traits']['barking']}/5",
                    "affection": c["traits"]["affection"],
                },
            }
            for c in candidates
        ],
        "hardConstraints": {
            "preferredSize": answers["preferredSize"],
            "livingSpace": answers["livingSpace"],
            "note": "이 제약을 어기는 견종은 추천 금지",
        },
    })