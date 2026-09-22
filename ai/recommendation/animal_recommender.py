from __future__ import annotations

import json
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_client import create_llm
from ai.llm_output import extract_json, json_text
from ai.recommendation.animal_matching import (
    PreferenceValidationError,
    build_llm_context,
    rank_animals,
)
from ai.recommendation.preference_matching import validate_preference_answers

LLM = create_llm(600)


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "보호소 유기견 후보 목록(candidates)과 사용자의 반려동물 선호 답변(userPreference), "
        "알고리즘이 계산한 적합도 점수(matchScore)를 근거로, 가장 잘 맞는 유기견을 "
        "최대 3마리까지 추천한다."
    ),
    "rules": [
        "후보 목록(candidates)에 있는 유기견(animalId)만 추천한다. 목록에 없는 강아지를 지어내지 않는다.",
        "각 추천마다 이유를 짧게(1~2문장) 쓴다. 반드시 사용자 답변(userPreference)의 근거를 "
        "인용한다. (예: 활동량 선호가 높아 에너지 높은 견종과 잘 맞습니다)",
        "하드 제약(hardConstraints: 공간, 크기)을 어기는 유기견은 절대 추천하지 않는다.",
        "적합도 점수(matchScore)는 참고용이다. 나이, 성별, 중성화 여부 등 profile 정보를 "
        "함께 고려해 더 나은 선택이 있으면 순서를 바꿔도 되지만, 이유에 그 판단 근거를 명시한다.",
        "첫 번째 추천이 최우선 추천이다.",
        "한국어로 쓰고, outputFormat에 정의된 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "recommendations 키를 가진 JSON 객체만 출력한다.",
        "example": {
            "recommendations": [
                {"animalId": 101, "reason": "<짧은 이유>"}
            ]
        },
        "keys": {
            "recommendations": "최대 3개의 추천 배열. 각 항목은 animalId/reason 키를 가진다.",
        },
    },
})


# LLM이 뽑은 추천 검증
def _validate_recommendations(
    data: Dict[str, Any],
    valid_ids: set,
    ranked_by_id: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    recs = data.get("recommendations")
    if not isinstance(recs, list) or not recs:
        raise ValueError("recommendations 배열이 비어있다")

    cleaned: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for rec in recs[:3]:
        if not isinstance(rec, dict):
            continue
        try:
            animal_id = int(rec.get("animalId"))
        except (TypeError, ValueError):
            continue
        reason = str(rec.get("reason") or "").strip()
        if animal_id not in valid_ids or animal_id in seen_ids or not reason:
            continue  # 후보 외 유기견, 중복, 이유 없는 항목은 버린다
        seen_ids.add(animal_id)

        ranked = ranked_by_id[animal_id]
        cleaned.append({
            "animal_id": animal_id,
            "breed": ranked["breed"],
            "nameKo": ranked["nameKo"],
            "matchScore": ranked["matchScore"],
            "reason": reason,
        })

    if not cleaned:
        raise ValueError("유효한 추천이 없다")
    return cleaned


# LLM 실패 시 알고리즘 순위로 응답을 만드는 fallback
def _algorithmic_fallback(ranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "animal_id": r["animal_id"],
            "breed": r["breed"],
            "nameKo": r["nameKo"],
            "matchScore": r["matchScore"],
            "reason": (
                f"적합도 {r['matchScore']}점으로 조건(공간, 크기, 활동량, 소음, 털, 애정표현)에 "
                f"가장 잘 맞는 유기견입니다."
            ),
        }
        for r in ranked[:3]
    ]


# 유기견 AI 추천기: 알고리즘 스코어링 -> LLM 추천 -> 실패 시 fallback
async def recommend_animals_ai(animals: List[Any], answers: Dict[str, Any]) -> Dict[str, Any]:
    answers = validate_preference_answers(answers)

    # 하드 제약을 통과한 유기견만 후보로 삼음
    ranked = rank_animals(animals, answers, top_n=5)
    if not ranked:
        raise PreferenceValidationError(
            "선호 조건(공간/크기)에 맞는 유기견 후보가 없습니다.",
            field="livingSpace",
        )

    valid_ids = {r["animal_id"] for r in ranked}
    ranked_by_id = {r["animal_id"]: r for r in ranked}

    try:
        context = build_llm_context(animals, answers, ranked, top_n=5)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]
        response = await LLM.ainvoke(messages)
        data = extract_json(response.content)
        recommendations = _validate_recommendations(data, valid_ids, ranked_by_id)
        source = "ai"
    except Exception as e:
        print(f"[animal_recommender] LLM 추천 실패, 알고리즘 fallback 사용: {type(e).__name__}: {e}")
        return {
            "recommendations": _algorithmic_fallback(ranked),
            "source": "algorithm",
            "algorithmRanking": ranked,
        }

    return {
        "recommendations": recommendations,
        "source": source,
        "algorithmRanking": ranked,
    }
