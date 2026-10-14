from __future__ import annotations

from typing import Any, Dict, List

# 프론트가 숫자만 보낼 때 숫자 -> 백엔드 코드 변환 (PREF Q9~Q11)
PREF_NUMBER_TO_CODE: Dict[str, Dict[int, str]] = {
    "affectionStyle": {1: "skinship", 2: "moderate", 3: "independent"},
    "livingSpace": {1: "narrow", 2: "medium", 3: "large"},
    "preferredSize": {1: "small", 2: "medium", 3: "large", 4: "any"},
}

# 숫자 -> 화면 단답형 라벨
NEO_LABELS: Dict[int, str] = {
    1: "전혀 그렇지 않다",
    2: "그렇지 않다",
    3: "보통이다",
    4: "그렇다",
    5: "매우 그렇다",
}

PREF_Q1_LABELS: Dict[int, str] = {
    1: "전혀 감수 못함",
    2: "감수 어려움",
    3: "보통",
    4: "많이 감수 가능",
    5: "전혀 신경 안 씀",
}

PREF_Q2_LABELS: Dict[int, str] = {
    1: "매우 차분",
    2: "차분",
    3: "보통",
    4: "활동적",
    5: "매우 활동적",
}

PREF_Q3_LABELS: Dict[int, str] = {
    1: "전혀 민감하지 않음",
    2: "둔감",
    3: "보통",
    4: "민감",
    5: "매우 민감",
}

ANGER_LABELS: Dict[int, str] = {
    1: "전혀 그렇지 않다",
    2: "그렇지 않다",
    3: "그렇다",
    4: "매우 그렇다",
}

PCLR_LABELS: Dict[int, str] = {
    0: "전혀 그렇지 않다",
    1: "보통이다",
    2: "매우 그렇다",
}

PREF_CHOICE_LABELS: Dict[str, Dict[int, str]] = {
    "affectionStyle": {1: "애정표현 적극(스킨십형)", 2: "보통", 3: "독립적"},
    "livingSpace": {1: "좁은 실내 공간(원룸 등)", 2: "보통 아파트급", 3: "넓은 주택"},
    "preferredSize": {1: "소형", 2: "중형", 3: "대형", 4: "크기 무관"},
}

PREF_LIKERT_LABELS: Dict[str, Dict[int, str]] = {
    "sheddingTolerance": PREF_Q1_LABELS,
    "activityPreference": PREF_Q2_LABELS,
    "noiseSensitivity": PREF_Q3_LABELS,
}


def normalize_pref_numbers(values: Dict[str, Any]) -> Dict[str, Any]:
    """PREF 숫자 답변(Q9~Q11의 1~4)을 백엔드 코드값으로 변환. 리커트(Q6~Q8)는 그대로."""
    result: Dict[str, Any] = dict(values)
    for key, mapping in PREF_NUMBER_TO_CODE.items():
        raw = result.get(key)
        if isinstance(raw, bool):
            continue
        if isinstance(raw, int) and raw in mapping:
            result[key] = mapping[raw]
    return result


def answer_label(test: str, key: str, value: Any) -> str:
    """숫자(또는 PREF 코드값) -> 화면 단답형 라벨. 모르면 str(value)."""
    if test == "NEO":
        return NEO_LABELS.get(value, str(value)) if isinstance(value, int) else str(value)
    if test == "ANGER":
        return ANGER_LABELS.get(value, str(value)) if isinstance(value, int) else str(value)
    if test == "PCLR":
        return PCLR_LABELS.get(value, str(value)) if isinstance(value, int) else str(value)
    if test == "PREF":
        if key in PREF_LIKERT_LABELS and isinstance(value, int) and not isinstance(value, bool):
            return PREF_LIKERT_LABELS[key].get(value, str(value))
        if key in PREF_CHOICE_LABELS:
            if isinstance(value, int) and not isinstance(value, bool):
                return PREF_CHOICE_LABELS[key].get(value, str(value))
            code = PREF_NUMBER_TO_CODE.get(key, {})
            inv = {v: k for k, v in code.items()}
            if isinstance(value, str) and value in inv:
                return PREF_CHOICE_LABELS[key].get(inv[value], value)
        return str(value)
    return str(value)


def numbered_answers_to_llm(
    neo: Dict[str, int],
    preference_numbers: Dict[str, Any],
    anger: Dict[str, int],
    pclr: Dict[str, int],
) -> Dict[str, Any]:
    """1~21번 숫자 답변 -> 채점용 코드 + LLM 입력용 객체(question/answer/answerLabel)."""
    from services.assessment.questionnaire import QUESTIONS, order_items

    items: List[Dict[str, Any]] = []
    no = 1

    def _push(test: str, key: str, raw: Any, code: Any = None) -> None:
        nonlocal no
        items.append({
            "no": no,
            "test": test,
            "key": key,
            "question": QUESTIONS[test].get(key, key),
            "answer": raw,
            "code": code if code is not None else raw,
            "answerLabel": answer_label(test, key, raw),
        })
        no += 1

    for key in order_items("NEO"):
        _push("NEO", key, neo.get(key))
    for key in order_items("PREF"):
        raw = preference_numbers.get(key)
        code = raw
        if key in PREF_NUMBER_TO_CODE and isinstance(raw, int) and not isinstance(raw, bool):
            code = PREF_NUMBER_TO_CODE[key].get(raw, raw)
        _push("PREF", key, raw, code)
    for key in order_items("ANGER"):
        _push("ANGER", key, anger.get(key))
    for key in order_items("PCLR"):
        _push("PCLR", key, pclr.get(key))

    lines = [f"{it['no']}. [{it['test']}/{it['key']}] {it['question']} -> {it['answer']} ({it['answerLabel']})" for it in items]
    return {"answers": items, "textKo": "\n".join(lines)}