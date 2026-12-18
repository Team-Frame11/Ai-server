from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import (
    extract_json,
    json_text,
    response_finish_reason,
    response_text,
)
from services.llm.context import profile_object
from services.llm.usage import log_usage

logger = logging.getLogger(__name__)

LLM = create_llm(1500)

# 검사별 기본 정보: 키 -> (한글 이름, 원점수 최소/최대)
TEST_META: Dict[str, Dict[str, Dict[str, Any]]] = {
    "neo": {
        "responsibility": {"label": "책임감", "min": 1, "max": 5},
        "planning": {"label": "계획성", "min": 1, "max": 5},
        "emotionalStability": {"label": "정서적 안정성", "min": 1, "max": 5},
        "empathy": {"label": "공감 능력", "min": 1, "max": 5},
        "adaptability": {"label": "적응력", "min": 1, "max": 5},
    },
    "anger": {
        "emotionControl": {"label": "감정 조절", "min": 1, "max": 4},
        "selfControl": {"label": "자제력", "min": 1, "max": 4},
        "impulseControl": {"label": "충동 조절", "min": 1, "max": 4},
        "stressManagement": {"label": "스트레스 관리", "min": 1, "max": 4},
        "frustrationTolerance": {"label": "좌절 인내력", "min": 1, "max": 4},
    },
    "pclr": {
        "empathy": {"label": "공감(피해자 관점)", "min": 0, "max": 2},
        "responsibility": {"label": "책임감(양심)", "min": 0, "max": 2},
        "selfControl": {"label": "자제력(충동성)", "min": 0, "max": 2},
        "commitment": {"label": "약속 이행력", "min": 0, "max": 2},
        "respectForLife": {"label": "생명 존중", "min": 0, "max": 2},
    },
}

TEST_NAMES = {"neo": "NEO-PI(성격)", "anger": "공격성향", "pclr": "PCL-R(사이코패스 체크리스트)"}


# 원점수 -> 0~100 환산
def _to_percent(score: float, lo: int, hi: int) -> float:
    return round((score - lo) / (hi - lo) * 100, 1)


# 0~100 점수 -> 수준 문구
def _to_level(percent: float) -> str:
    if percent < 40:
        return "낮음"
    if percent >= 60:
        return "높음"
    return "보통"

PERSONALITY_AXES: Dict[str, Dict[str, Any]] = {
    "activityCapacity": {
        "label": "활동량 수용력",
        "sources": [
            ("neo", "emotionalStability"), ("neo", "adaptability"),
            ("anger", "stressManagement"), ("anger", "frustrationTolerance"),
            ("anger", "emotionControl"),
        ],
    },
    "noiseTolerance": {
        "label": "소음 감수성",
        "sources": [
            ("anger", "emotionControl"), ("anger", "frustrationTolerance"),
            ("neo", "emotionalStability"),
        ],
    },
    "affectionNeed": {
        "label": "애정 교감 욕구",
        "sources": [
            ("neo", "empathy"), ("neo", "responsibility"),
            ("pclr", "empathy"), ("pclr", "respectForLife"),
        ],
    },
    "careCapacity": {
        "label": "관리(털/그루밍) 감당력",
        "sources": [
            ("neo", "responsibility"), ("neo", "planning"),
            ("pclr", "responsibility"), ("pclr", "commitment"),
        ],
    },
}


# LLM 입력용: 검사별 문항 답변 객체를 만듬
def _input_object(
    neo: List[int],
    anger: List[int],
    pclr: List[int],
    interview_turns: Optional[List[Dict[str, Any]]] = None,
    profile: Optional[Any] = None,
) -> Dict[str, Any]:
    tests: Dict[str, Any] = {}
    for category, answers in (("neo", neo), ("anger", anger), ("pclr", pclr)):
        items: List[Dict[str, Any]] = []
        keys = list(TEST_META[category].keys())
        for key, raw in zip(keys, answers):
            meta = TEST_META[category][key]
            percent = _to_percent(raw, meta["min"], meta["max"])
            items.append({
                "key": key,
                "label": meta["label"],
                "rawScore": raw,
                "scale": f"{meta['min']}~{meta['max']}",
                "percent": percent,
                "level": _to_level(percent),
            })
        tests[category] = {"testName": TEST_NAMES[category], "answers": items}

    obj: Dict[str, Any] = {
        "tests": tests,
        "note": (
            "pclr(PCL-R)의 높은 점수는 충동성/반사회적 성향 위험 신호다. "
            "분석은 판단이 아닌 성향 해석으로 쓴다."
        ),
    }

    # 회원 상세 프로필(주거/생활환경)도 성격 해석의 보조 근거로 함께 넘김
    obj.update(profile_object(profile))

    # AI 면접 질문/답변도 성격 해석의 보조 근거로 함께 넘김
    interview_turns = [turn for turn in interview_turns or [] if turn.get("answer")]
    if interview_turns:
        obj["interview"] = {
            "turns": [
                {
                    "turn": i,
                    "question": str(turn.get("question") or ""),
                    "answer": str(turn.get("answer") or "답변 없음"),
                }
                for i, turn in enumerate(interview_turns, start=1)
            ],
            "note": (
                "지원자가 실제로 한 답변이다. 검사 점수와 함께 성향/양육 태도를 "
                "해석하는 근거로 쓰고, 답변에 없는 내용은 추측하지 않는다."
            ),
        }

    return obj


# 문항 점수만으로 계산하는 성격 벡터
def _deterministic_profile_vector(flat_items: List[Dict[str, Any]]) -> Dict[str, float]:
    scores = {(item["category"], item["key"]): float(item["percent"]) for item in flat_items}

    vector: Dict[str, float] = {}
    for axis, meta in PERSONALITY_AXES.items():
        values = [scores[ref] for ref in meta["sources"] if ref in scores]
        vector[axis] = round(sum(values) / len(values), 1) if values else 50.0
    return vector


# LLM이 준 profileVector를 0~100으로 정리, 값이 없으면 문항 기반 값으로 대체
def _clean_profile_vector(
    raw: Any,
    flat_items: List[Dict[str, Any]],
) -> Dict[str, float]:
    fallback = _deterministic_profile_vector(flat_items)
    if not isinstance(raw, dict):
        return fallback

    provided = False
    cleaned: Dict[str, float] = {}
    for axis in PERSONALITY_AXES:
        value = raw.get(axis)
        if value is None:
            cleaned[axis] = fallback[axis]
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            cleaned[axis] = fallback[axis]
            continue
        cleaned[axis] = round(min(100.0, max(0.0, number)), 1)
        provided = True

    return cleaned if provided else fallback


# 시스템 프롬프트 -> JSON 객체로 전달
SYSTEM_PROMPT = json_text({
    "role": "반려동물 입양 심리 평가 전문가",
    "task": (
        "입양 지원자가 치른 3개 심리 검사(NEO-PI, 공격성향, PCL-R)의 문항별 답변과 "
        "AI 면접 질문/답변을 근거로, 지원자가 어떤 성격인지 항목별로 분석한다."
    ),
    "rules": [
        "각 항목(traits)마다 그 항목의 점수(level)에 맞는 해석을 1~2문장으로 쓴다.",
        "analysis에는 반드시 답변 점수를 근거로 쓴다. 점수와 어긋나는 해석을 하지 않는다.",
        "interview 기록이 있으면 지원자의 실제 답변을 보조 근거로만 참고한다. "
        "검사 점수와 크게 어긋나는 해석을 하거나, 답변에 없는 내용을 지어내지 않는다.",
        "profile(지원자 상세정보)이 있으면 생활환경 정보를 보조 근거로만 참고한다. "
        "프로필은 성격 검사 점수를 대체하지 않는다.",
        "극단적 단정이나 진단 표현(예: ~병, ~장애)을 쓰지 않고, 성향 해석으로 부드럽게 쓴다.",
        "pclr 점수가 낮으면(위험 신호) 보완이 필요한 점을 조심스럽게 언급한다.",
        "overallSummary는 검사 3개와 면접을 종합해 이 지원자가 반려동물을 어떤 태도로 "
        "키울 것 같은지 포함해 3~5문장으로 쓴다.",
        "profileVector 4개 축(활동량 수용력/소음 감수성/애정 교감 욕구/관리 감당력)을 "
        "0~100 정수로 산출한다. 검사 점수를 기본으로 하고 면접 답변으로 보정한다.",
        "한국어로 쓰고, outputFormat에 정의된 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "traits 배열, overallSummary, profileVector 키를 가진 JSON 객체만 출력한다.",
        "example": {
            "traits": [
                {"key": "responsibility", "analysis": "책임감 점수가 높아 식사와 돌봄 등 기본 양육을 꾸준히 해냄 것으로 보입니다."}
            ],
            "overallSummary": "종합 요약 3~5문장",
            "profileVector": {
                "activityCapacity": 70,
                "noiseTolerance": 55,
                "affectionNeed": 80,
                "careCapacity": 65,
            },
        },
        "keys": {
            "traits": "입력으로 받은 모든 항목(key)마다 analysis 문장을 담은 배열.",
            "overallSummary": "검사 3개 + 면접을 종합한 성격 요약 (3~5문장)",
            "profileVector": (
                "activityCapacity/noiseTolerance/affectionNeed/careCapacity 를 "
                "0~100 정수로 담은 객체."
            ),
        },
    },
})


# LLM이 내놓은 항목별 분석을 입력 항목과 결합해 유효한 형태로 정리
def _merge_llm_result(
    data: Dict[str, Any],
    items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    llm_by_key: Dict[str, str] = {}
    for trait in data.get("traits") or []:
        if not isinstance(trait, dict):
            continue
        key = str(trait.get("key") or "").strip()
        analysis = str(trait.get("analysis") or "").strip()
        if key and analysis:
            llm_by_key[key] = analysis

    if not llm_by_key:
        raise ValueError("LLM 응답에 유효한 traits가 없다")

    merged: List[Dict[str, Any]] = []
    for item in items:
        merged.append({
            "key": item["key"],
            "label": item["label"],
            "category": item["category"],
            "score": item["percent"],
            "level": item["level"],
            "analysis": llm_by_key.get(item["key"], ""),
        })
    return merged


# AI 성격 분석 실행
async def analyze_personality_ai(
    neo: List[int],
    anger: List[int],
    pclr: List[int],
    interview_turns: Optional[List[Dict[str, Any]]] = None,
    profile: Optional[Any] = None,
) -> Dict[str, Any]:

    input_obj = _input_object(neo, anger, pclr, interview_turns, profile)

    # 검사별 items를 category와 함께 평탄화
    flat_items: List[Dict[str, Any]] = []
    for category, test in input_obj["tests"].items():
        for item in test["answers"]:
            flat_items.append({**item, "category": category})

    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(input_obj)),
        ]
        response = await LLM.ainvoke(messages)
        log_usage("assessment.personality_analysis", response)
        content = response_text(response)
        if not content.strip():
            # 추론 모델이 토큰 예산을 사고에 다 쓰면 본문이 빈 채로 온다. 한 번 더 시도한다.
            logger.warning(
                "[personality_analysis] LLM 응답이 비어 있어 1회 재시도 (finish_reason=%s)",
                response_finish_reason(response),
            )
            response = await LLM.ainvoke(messages)
            log_usage("assessment.personality_analysis.retry", response)
            content = response_text(response)
        data = extract_json(content)
        traits = _merge_llm_result(data, flat_items)
        summary = str(data.get("overallSummary") or "").strip()
        if not summary:
            raise ValueError("LLM 응답에 overallSummary가 없다")
        profile_vector = _clean_profile_vector(data.get("profileVector"), flat_items)
        source = "ai"
    except Exception as e:
        logger.warning(
            "[personality_analysis] LLM 분석 실패, 규칙 기반 fallback 사용: %s: %s",
            type(e).__name__,
            e,
        )
        traits = [
            {
                "key": item["key"],
                "label": item["label"],
                "category": item["category"],
                "score": item["percent"],
                "level": item["level"],
                "analysis": f"{item['label']} 수준이 {item['level']}입니다. (점수 {item['percent']}점 기준)",
            }
            for item in flat_items
        ]
        summary = "세 검사의 점수를 종합하면 위 항목들의 수준과 같습니다."
        profile_vector = _deterministic_profile_vector(flat_items)
        source = "algorithm"

    return {
        "analysisSource": source,
        "traits": traits,
        "overallSummary": summary,
        "profileVector": profile_vector,
    }