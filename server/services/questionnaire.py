from __future__ import annotations

from typing import Dict, List, Tuple

# 질문지
QUESTIONS: Dict[str, Dict[str, str]] = {
    "NEO": {
        "responsibility": "귀찮거나 힘들어도 반려동물의 식사·산책·위생 관리는 끝까지 책임진다.",
        "planning": "사료 구매, 예방접종, 병원비 등 양육 전반을 차근차근 계획한다.",
        "emotionalStability": "반려동물이 돌발 행동이나 실수를 해도 당황하지 않고 의연하게 대처한다.",
        "empathy": "아이의 행동이나 기분 변화를 민감하게 감지해 아픔과 불안을 세심히 살핀다.",
        "adaptability": "새로운 양육법이나 훈련 방식을 거부감 없이 즐겁게 받아들인다."
    },
    "DISC": {
        "D": "응급 상황이 발생하면 머뭇거리지 않고 즉각 판단하여 신속히 대처한다.",
        "I": "아낌없는 칭찬과 리액션으로 교감하며 함께 어울리는 시간을 즐긴다.",
        "S": "매일 반복되는 산책과 밥주기 등 일상적인 루틴을 차분하고 꾸준하게 이어나간다.",
        "C": "사료 양이나 훈련 수칙 등 정해진 가이드라인과 세부 기준을 엄격하게 준수한다.",
        "SD": "빠른 대처나 결과보다 아이가 느낄 정서적 평온함과 포용을 최우선으로 둔다."
    },
    "ANGER": {
        "emotionControl": "답답해도 물건을 던지거나 소리 지르지 않는다.",
        "selfControl": "상대가 실수해도 멈추어 생각한다.",
        "impulseControl": "순간 기분으로 거친 말·행동을 하지 않는다.",
        "stressManagement": "격한 감정을 건강하게 해소한다.",
        "frustrationTolerance": "성가신 상황이 계속돼도 이성을 잃지 않는다.",
    },
    "PCLR": {
        "empathy": "타인의 고통에 진심으로 공감하고 미안함을 느낀다.",
        "responsibility": "관리 소홀 시 강한 양심의 가책을 느낀다.",
        "selfControl": "충동으로 무책임한 행동을 하지 않는다.",
        "commitment": "생애 전체 의무에 대한 약속을 잘 지킨다.",
        "respectForLife": "대상을 자신의 이익을 위한 도구로 이용하지 않는다.",
    },
}

# 답변
SCALE = {
    "NEO": 5,      # 1 ~ 5
    "DISC": 5,     # 1 ~ 5
    "ANGER": 4,    # 1 ~ 4
    "PCLR": 3,     # 0 ~ 2
}

#역문항
REVERSE_ITEMS: Dict[str, List[str]] = {
    "NEO": [],
    "DISC": [],
    "ANGER": [],
    "PCLR": [],
}

# 순서
ORDER: Dict[str, List[str]] = {
    "NEO": ["responsibility", "planning", "emotionalStability", "empathy", "adaptability"],
    "DISC": ["D", "I", "S", "C", "SD"],
    "ANGER": ["emotionControl", "selfControl", "impulseControl", "stressManagement", "frustrationTolerance"],
    "PCLR": ["empathy", "responsibility", "selfControl", "commitment", "respectForLife"],
}

# 올바른 답변이 아닐 때 던지는 에러
class QuestionnaireValidationError(ValueError):
    def __init__(self, message: str, field: str | None = None, detail: object = None):
        super().__init__(message)
        self.field = field
        self.detail = detail


def questionnaire_items(test: str) -> List[Tuple[str, str]]:
    items = QUESTIONS.get(test, {})
    return [(key, items[key]) for key in ORDER.get(test, list(items.keys()))]


def order_items(test: str) -> List[str]:
    return ORDER.get(test, list(QUESTIONS.get(test, {}).keys()))

# 프론트한테 전달하는 용도(전체 전달)
def all_questionnaire_items() -> Dict[str, List[Tuple[str, str]]]:
    return {t: questionnaire_items(t) for t in ["NEO", "DISC", "ANGER", "PCLR"]}

# 역문항 점수 계산법
def apply_reverse_key(raw_value: int, key: str, test: str) -> int:
    if key in REVERSE_ITEMS.get(test, []):
        scale_max = SCALE[test]
        return (scale_max + 1) - raw_value
    return raw_value

# 검사 스케일에 맞는 값인지 확인 후 반환
def validate_answer_value(value: int, test: str) -> int:
    scale_max = SCALE[test]
    if test == "PCLR":
        if not (0 <= value <= 2):
            raise QuestionnaireValidationError(
                f"PCLR 값은 0~2 사이여야 합니다. 입력값: {value}",
                field="pclr",
                detail={"value": value, "allowed_range": [0, 2]},
            )
    else:
        if not (1 <= value <= scale_max):
            raise QuestionnaireValidationError(
                f"{test} 값은 1~{scale_max} 사이여야 합니다. 입력값: {value}",
                field=test,
                detail={"value": value, "allowed_range": [1, scale_max]},
            )
    return value