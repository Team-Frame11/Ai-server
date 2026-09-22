from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_client import create_llm
from ai.llm_output import extract_json, json_text
from ai.recommendation.preference_matching import (
    AFFECTION_MATCH_SCORE,
    BREEDS,
    PreferenceValidationError,
    score_breeds,
    validate_preference_answers,
)

LLM = create_llm(600)

# 성격 벡터 축별 가중치 (합계 100)
PERSONALITY_WEIGHTS: Dict[str, int] = {
    "activity": 35,
    "noise": 20,
    "affection": 25,
    "care": 20,
}

# PREF(선호) 점수를 최종 점수에 섞는 비중 (나머지는 성격 점수)
PREFERENCE_BLEND = 0.5

VECTOR_KEYS = ("activityCapacity", "noiseTolerance", "affectionNeed", "careCapacity")

VECTOR_LABELS: Dict[str, str] = {
    "activityCapacity": "활동량 수용력",
    "noiseTolerance": "소음 감수성",
    "affectionNeed": "애정 교감 욕구",
    "careCapacity": "관리(털/그루밍) 감당력",
}


# 성격 벡터를 항상 4개 축(0~100)으로 채운다. 누락 축은 중립값(50)으로 둠
def _normalize_vector(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, dict):
        return {key: 50.0 for key in VECTOR_KEYS}

    vector: Dict[str, float] = {}
    for key in VECTOR_KEYS:
        value = raw.get(key)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 50.0
        vector[key] = round(min(100.0, max(0.0, number)), 1)
    return vector


# 애정 교감 욕구 점수 -> 견종 affection 코드 목표값
def _affection_target(need: float) -> str:
    if need >= 60:
        return "skinship"
    if need < 40:
        return "independent"
    return "moderate"


# 견종 1종의 성격 적합도(0~100)를 계산
def _personality_score(vector: Dict[str, float], breed: Dict[str, Any]) -> float:
    activity_fit = 100 - abs(vector["activityCapacity"] - breed["energy"] / 5 * 100)
    noise_fit = 100 - max(0.0, breed["barking"] / 5 * 100 - vector["noiseTolerance"])
    care_fit = 100 - max(0.0, breed["shedding"] / 5 * 100 - vector["careCapacity"])
    affection_fit = float(
        AFFECTION_MATCH_SCORE[_affection_target(vector["affectionNeed"])].get(breed["affection"], 50)
    )

    parts: List[tuple] = [
        (activity_fit, PERSONALITY_WEIGHTS["activity"]),
        (noise_fit, PERSONALITY_WEIGHTS["noise"]),
        (affection_fit, PERSONALITY_WEIGHTS["affection"]),
        (care_fit, PERSONALITY_WEIGHTS["care"]),
    ]
    total_weight = sum(w for _, w in parts)
    return round(sum(v * w for v, w in parts) / total_weight, 1)


# 성격 벡터(+선택: PREF 답변)로 견종 순위를 계산
def rank_breeds(
    vector: Dict[str, float],
    preference: Optional[Dict[str, Any]] = None,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    # 성격 적합도와 PREF 적합도를 결합해 상위 top_n개 견종을 반환
    if preference:
        validate_preference_answers(preference)
        # score_breeds는 PREF의 하드 제약(공간/크기)을 통과한 견종만 돌려줌
        pref_scores = {
            c["breed"]: c["matchScore"] for c in score_breeds(preference, top_n=len(BREEDS))
        }
        allowed_labels = set(pref_scores)
    else:
        pref_scores = {}
        allowed_labels = {b["label"] for b in BREEDS}

    scored: List[Dict[str, Any]] = []
    for breed in BREEDS:
        if breed["label"] not in allowed_labels:
            continue

        personality_score = _personality_score(vector, breed)
        if pref_scores:
            final_score = round(
                personality_score * (1 - PREFERENCE_BLEND)
                + pref_scores[breed["label"]] * PREFERENCE_BLEND,
                1,
            )
        else:
            final_score = personality_score

        scored.append({
            "breed": breed["label"],
            "nameKo": breed["nameKo"],
            "size": breed["size"],
            "space": breed["space"],
            "matchScore": final_score,
            "personalityScore": personality_score,
            "preferenceScore": pref_scores.get(breed["label"]),
            "traits": {
                "shedding": breed["shedding"],
                "energy": breed["energy"],
                "barking": breed["barking"],
                "affection": breed["affection"],
            },
        })

    scored.sort(key=lambda x: x["matchScore"], reverse=True)
    return scored[:top_n]


# LLM에게 넘길 JSON 컨텍스트
def build_llm_context(
    vector: Dict[str, float],
    personality_result: Dict[str, Any],
    preference: Optional[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> str:
    from ai.recommendation.answer_labels import preference_answers_object

    context: Dict[str, Any] = {
        "userPersonality": {
            "overallSummary": personality_result.get("overallSummary") or "",
            "profileVector": {
                VECTOR_LABELS[key]: f"{vector[key]}/100"
                for key in VECTOR_KEYS
            },
        },
        "candidates": [
            {
                "breed": c["breed"],
                "nameKo": c["nameKo"],
                "matchScore": c["matchScore"],
                "personalityScore": c["personalityScore"],
                "preferenceScore": c["preferenceScore"],
                "traits": {
                    "shedding": f"{c['traits']['shedding']}/5",
                    "energy": f"{c['traits']['energy']}/5",
                    "barking": f"{c['traits']['barking']}/5",
                    "affection": c["traits"]["affection"],
                },
            }
            for c in candidates
        ],
    }

    if preference:
        context["userPreference"] = preference_answers_object(preference)["preference"]["answers"]
        context["hardConstraints"] = {
            "preferredSize": preference["preferredSize"],
            "livingSpace": preference["livingSpace"],
            "note": "이 제약을 어기는 견종은 추천 금지",
        }
    else:
        context["userPreference"] = "제공되지 않음 (성격 적합도만 사용)"

    return json_text(context)


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "지원자의 성격 분석 결과(userPersonality)와 반려동물 선호 답변(userPreference), "
        "알고리즘이 계산한 견종 후보(candidates)를 근거로, 성격에 가장 잘 맞는 견종을 "
        "최대 3개까지 추천한다."
    ),
    "rules": [
        "후보 목록(candidates)에 있는 견종만 추천한다. 목록에 없는 견종을 지어내지 않는다.",
        "각 추천마다 이유를 1~2문장으로 쓴다. 성격 벡터(활동량 수용력/소음 감수성/"
        "애정 교감 욕구/관리 감당력) 근거를 반드시 하나 이상 인용한다.",
        "userPreference가 제공된 경우, 선호 답변 근거도 함께 인용한다.",
        "하드 제약(hardConstraints: 공간, 크기)을 어기는 견종은 절대 추천하지 않는다.",
        "matchScore/personalityScore는 참고용이다. 성격 근거상 더 나은 선택이 있으면 "
        "순서를 바꿔도 되지만, 이유에 그 판단 근거를 명시한다.",
        "첫 번째 추천이 최우선 추천이다.",
        "한국어로 쓰고, outputFormat에 정의된 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "recommendations 키를 가진 JSON 객체만 출력한다.",
        "example": {
            "recommendations": [
                {"breed": "<label>", "nameKo": "<한글명>", "reason": "<짧은 이유>"}
            ]
        },
        "keys": {
            "recommendations": "최대 3개의 추천 배열. 각 항목은 breed/nameKo/reason 키를 가진다.",
        },
    },
})


# 견종 label -> 한글명
def _label_to_nameko(label: str) -> str:
    for b in BREEDS:
        if b["label"] == label:
            return b["nameKo"]
    return label


# LLM이 뽑은 추천 검증 (후보 외 견종/이유 없는 항목 제거)
def _validate_recommendations(
    data: Dict[str, Any], valid_labels: set
) -> List[Dict[str, Any]]:
    recs = data.get("recommendations")
    if not isinstance(recs, list) or not recs:
        raise ValueError("recommendations 배열이 비어있다")

    cleaned: List[Dict[str, Any]] = []
    seen: set = set()
    for rec in recs[:3]:
        if not isinstance(rec, dict):
            continue
        label = rec.get("breed")
        reason = str(rec.get("reason") or "").strip()
        if label not in valid_labels or label in seen or not reason:
            continue
        seen.add(label)
        cleaned.append({
            "breed": label,
            "nameKo": rec.get("nameKo") or _label_to_nameko(label),
            "reason": reason,
        })

    if not cleaned:
        raise ValueError("유효한 추천이 없다")
    return cleaned


# LLM 실패 시 알고리즘 순위로 응답을 만드는 fallback
def _algorithmic_fallback(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "breed": c["breed"],
            "nameKo": c["nameKo"],
            "reason": (
                f"성격 적합도 {c['personalityScore']}점"
                + (
                    f", 선호 적합도 {c['preferenceScore']}점"
                    if c.get("preferenceScore") is not None
                    else ""
                )
                + f"으로 종합 {c['matchScore']}점입니다. 활동량·소음·애정·관리 성향이 "
                "지원자 성격과 가장 잘 맞는 견종입니다."
            ),
        }
        for c in candidates[:3]
    ]


# 성격 기반 견종 추천기: 성격 벡터 + PREF -> 점수화 -> LLM 추천 -> 실패 시 fallback
async def recommend_breeds_by_personality_ai(
    personality_result: Dict[str, Any],
    preference: Optional[Dict[str, Any]] = None,
    top_n: int = 3,
) -> Dict[str, Any]:
    """성격 분석 결과(+선택: PREF 답변)로 견종을 추천한다.

    반환: {"recommendations": [...], "source": "ai"|"algorithm",
           "algorithmRanking": [...], "profileVector": {...}}
    """
    vector = _normalize_vector(personality_result.get("profileVector"))

    # 하드 제약(공간/크기)까지 반영해 후보를 뽑는다.
    candidates = rank_breeds(vector, preference, top_n=5)
    if not candidates:
        raise PreferenceValidationError(
            "선호 조건(공간/크기)에 맞는 견종 후보가 없습니다.",
            field="livingSpace",
        )

    valid_labels = {c["breed"] for c in candidates}

    try:
        context = build_llm_context(vector, personality_result, preference, candidates)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]
        response = await LLM.ainvoke(messages)
        data = extract_json(response.content)
        recommendations = _validate_recommendations(data, valid_labels)[:top_n]
        source = "ai"
    except Exception as e:
        print(f"[personality_matching] LLM 추천 실패, 알고리즘 fallback 사용: {type(e).__name__}: {e}")
        return {
            "recommendations": _algorithmic_fallback(candidates)[:top_n],
            "source": "algorithm",
            "algorithmRanking": candidates,
            "profileVector": vector,
        }

    return {
        "recommendations": recommendations,
        "source": source,
        "algorithmRanking": candidates,
        "profileVector": vector,
    }
