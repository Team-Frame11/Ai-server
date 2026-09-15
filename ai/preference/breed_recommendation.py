from __future__ import annotations

import json
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_output import extract_json, json_text
from ai.preference.preference_matching import (
    BREEDS,
    PreferenceValidationError,
    build_llm_context,
    candidate_breeds,
    score_breeds,
    validate_preference_answers,
)

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=400,
)


# 시스템 프롬프트 -> json 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "사용자의 반려동물 선호 답변과 알고리즘이 계산한 상위 후보 견종을 근거로, "
        "가장 잘 맞는 견종을 최대 3개까지 추천한다."
    ),
    "rules": [
        "후보 목록(candidates)에 있는 견종만 추천한다. 목록에 없는 견종을 지어내지 않는다.",
        "각 추천마다 이유를 짧게(1~2문장) 쓴다. 반드시 사용자 답변(userPreference)의 "
        "근거를 인용한다. (예: 활동량 선호가 높아 에너지 높은 견종과 잘 맞습니다)",
        "하드 제약(hardConstraints: 공간, 크기)을 어기는 견종은 절대 추천하지 않는다.",
        "후보의 알고리즘 적합도 점수(matchScore)는 참고용이다. 사용자 답변 맥락상 "
        "더 나은 선택이 있으면 순서를 바꿔도 되지만, 이유에 그 판단 근거를 명시한다.",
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

# 동물 추천 검증기(LLM이 규칙에 알맞게 잘 뽑았는지 검증)
def _validate_recommendations(
    data: Dict[str, Any], valid_labels: set, answers: Dict[str, Any]
) -> List[Dict[str, Any]]:
    recs = data.get("recommendations")
    if not isinstance(recs, list) or not recs:
        raise ValueError("recommendations 배열이 비어있다")

    cleaned: List[Dict[str, Any]] = []
    for rec in recs[:3]:
        if not isinstance(rec, dict):
            continue
        label = rec.get("breed")
        reason = (rec.get("reason") or "").strip()
        if label not in valid_labels or not reason:
            continue  # 후보 외 견종이거나 이유 없으면 버린다
        cleaned.append({
            "breed": label,
            "nameKo": rec.get("nameKo") or _label_to_nameko(label),
            "reason": reason,
        })

    if not cleaned:
        raise ValueError("유효한 추천이 없다")
    return cleaned

# 견종을 한국 이름으로 변환
def _label_to_nameko(label: str) -> str:
    for b in BREEDS:
        if b["label"] == label:
            return b["nameKo"]
    return label

# LLM 실패 시 알고리즘 방식으로 변환해서 대비하는 함수
def _algorithmic_fallback(answers: Dict[str, Any]) -> Dict[str, Any]:
    top = score_breeds(answers, top_n=3)
    return {
        "recommendations": [
            {
                "breed": c["breed"],
                "nameKo": c["nameKo"],
                "reason": (
                    f"적합도 {c['matchScore']}점으로 조건(공간, 크기, 활동량, 소음, 털, 애정표현)에 "
                    f"가장 잘 맞는 견종입니다."
                ),
            }
            for c in top
        ],
        "source": "algorithm",
    }


# AI 견종 추천기
async def recommend_breeds_ai(answers: Dict[str, Any]) -> Dict[str, Any]:
    answers = validate_preference_answers(answers)

    candidates = candidate_breeds(answers)
    if not candidates:
        raise PreferenceValidationError(
            "선호 조건(공간/크기)에 맞는 견종 후보가 없습니다.",
            field="livingSpace",
        )
    valid_labels = {b["label"] for b in candidates}

    top = score_breeds(answers, top_n=5)

    try:
        context = build_llm_context(answers, top_n=5)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]
        response = await LLM.ainvoke(messages)
        data = extract_json(response.content)
        recommendations = _validate_recommendations(data, valid_labels, answers)
        source = "ai"
    except Exception as e:
        print(f"[breed_recommendation] LLM 추천 실패, 알고리즘 fallback 사용: {type(e).__name__}: {e}")
        return {**_algorithmic_fallback(answers), "algorithmRanking": top}

    return {
        "recommendations": recommendations,
        "source": source,
        "algorithmRanking": top,
    }
