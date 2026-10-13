from __future__ import annotations

from typing import Any, Dict, List

# PREF 선택형 답변을 한국어로 바꾸기 위한 라벨
PREF_LABELS: Dict[str, Dict[str, str]] = {
    "affectionStyle": {"skinship": "애정표현 적극(스킨십형)", "moderate": "보통", "independent": "독립적"},
    "livingSpace": {"narrow": "좁은 실내 공간(원룸 등)", "medium": "보통 아파트급", "large": "넓은 주택"},
    "preferredSize": {"small": "소형", "medium": "중형", "large": "대형", "any": "크기 무관"},
}

# PREF 답변을 JSON 객체로 변환
def preference_answers_object(answers: Dict[str, Any]) -> Dict[str, Any]:
    from services.assessment.questionnaire import QUESTIONS, order_items

    question_texts = QUESTIONS["PREF"]

    items: List[Dict[str, Any]] = []
    for key in order_items("PREF"):
        value = answers.get(key)
        if value is None:
            continue
        item: Dict[str, Any] = {
            "key": key,
            "question": question_texts.get(key, key),
            "answer": value,
        }
        if key in PREF_LABELS:
            item["answerLabel"] = PREF_LABELS[key].get(str(value), str(value))
        items.append(item)

    return {"preference": {"answers": items}}

# PREF 답변을 한국어 텍스트로 변환
def preference_text_ko(answers: Dict[str, Any]) -> str:
    obj = preference_answers_object(answers)
    lines: List[str] = []
    for item in obj["preference"]["answers"]:
        label = item.get("answerLabel")
        if label:
            lines.append(f"- {item['key']}: {item['answer']} ({label})")
        else:
            lines.append(f"- {item['key']}: {item['answer']}")
    return "\n".join(lines)