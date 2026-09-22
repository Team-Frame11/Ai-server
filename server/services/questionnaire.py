from __future__ import annotations

from typing import Any, Dict, List, Tuple

# 질문지
QUESTIONS: Dict[str, Dict[str, str]] = {
    "NEO": {
        "responsibility": "지치고 힘들더라도 최소한 해야 할 기본 일과나 정돈은 미루지 않고 해낸다.",
        "planning": "목돈이 나갈 일이나 장기적인 일정을 앞두고 지출 계획과 단계별 일정을 사전에 미리 세운다.",
        "emotionalStability": "예상치 못한 문제나 갑작스러운 변화가 발생해도 당황하지 않고 평정심을 유지한다.",
        "empathy": "주변 사람들의 표정이나 행동 변화를 빠르게 눈치채고 마음 상태를 잘 살핀다.",
        "adaptability": "기존 방식을 고집하기보다 새로운 규칙이나 방식이 들어오면 즐겁게 받아들인다."
    },
    "PREF": {
        "sheddingTolerance": "반려동물의 털 빠짐과 날림을 어느 정도까지 감수할 수 있나요?",
        "activityPreference": "반려동물의 활동량은 어느 정도가 좋나요?",
        "noiseSensitivity": "반려동물의 소리나 울음에 얼마나 민감한가요?",
        "affectionStyle": "반려동물이 애정을 표현하는 방식 중 어떤 성향을 선호하나요?",
        "livingSpace": "반려동물이 생활할 공간은 어느 정도인가요?",
        "preferredSize": "어떤 크기의 반려동물과 함께 생활하고 싶나요?",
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
    "PREF": 0,     # 리커트 3문항은 1~5, 선택 3문항은 별도 검증 (preference_matching)
    "ANGER": 4,    # 1 ~ 4
    "PCLR": 3,     # 0 ~ 2
}

# 역문항
REVERSE_ITEMS: Dict[str, List[str]] = {
    "NEO": [],
    "PREF": [],
    "ANGER": [],
    "PCLR": [],
}

# 순서
ORDER: Dict[str, List[str]] = {
    "NEO": ["responsibility", "planning", "emotionalStability", "empathy", "adaptability"],
    "PREF": ["sheddingTolerance", "activityPreference", "noiseSensitivity", "affectionStyle", "livingSpace", "preferredSize"],
    "ANGER": ["emotionControl", "selfControl", "impulseControl", "stressManagement", "frustrationTolerance"],
    "PCLR": ["empathy", "responsibility", "selfControl", "commitment", "respectForLife"],
}

# PREF 선택형 문항의 유효한 옵션값 (Q4~Q6)
PREF_CHOICES: Dict[str, List[str]] = {
    "affectionStyle": ["skinship", "moderate", "independent"],
    "livingSpace": ["narrow", "medium", "large"],
    "preferredSize": ["small", "medium", "large", "any"],
}

# PREF 리커트 문항 (1~5)
PREF_LIKERT_KEYS = ["sheddingTolerance", "activityPreference", "noiseSensitivity"]

# 프론트엔드가 검사를 진행하는 순서 (NEO-PI → PREF → ANGER → PCLR).
TEST_ORDER: List[str] = ["NEO", "PREF", "ANGER", "PCLR"]

# 올바른 답변이 아닐 때 던지는 에러
class QuestionnaireValidationError(ValueError):
    def __init__(self, message: str, field: str | None = None, detail: object = None):
        super().__init__(message)
        self.field = field
        self.detail = detail


# 검사 1개의 문항 (key, 텍스트) 목록을 순서대로 반환
def questionnaire_items(test: str) -> List[Tuple[str, str]]:
    items = QUESTIONS.get(test, {})
    return [(key, items[key]) for key in ORDER.get(test, list(items.keys()))]


# 검사 1개의 문항 key 순서만 반환
def order_items(test: str) -> List[str]:
    return ORDER.get(test, list(QUESTIONS.get(test, {}).keys()))

# 프론트한테 전달하는 용도
def all_questionnaire_items() -> Dict[str, List[Tuple[str, str]]]:
    return {t: questionnaire_items(t) for t in TEST_ORDER}

# 역문항 점수 계산법
def apply_reverse_key(raw_value: int, key: str, test: str) -> int:
    if key in REVERSE_ITEMS.get(test, []):
        scale_max = SCALE[test]
        return (scale_max + 1) - raw_value
    return raw_value

# 검사 스케일에 맞는 값인지 확인 후 반환
def validate_answer_value(value: int, test: str) -> int:
    if test == "PREF":
        raise QuestionnaireValidationError(
            "PREF 답변은 validate_answer_value로 검증하지 않는다. preference_matching을 사용하세요.",
            field="PREF",
        )
    # bool은 int의 하위 타입이라 True/False가 점수로 통과해버린다. 명시적으로 막는다.
    if isinstance(value, bool) or not isinstance(value, int):
        raise QuestionnaireValidationError(
            f"{test} 값은 정수여야 합니다. 입력값: {value!r}",
            field=test,
            detail={"value": value},
        )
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