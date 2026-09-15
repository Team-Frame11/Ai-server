from server.schemas.questionnaire import QuestionnaireComputedRequest
from server.services.questionnaire import (
    PREF_CHOICES,
    PREF_LIKERT_KEYS,
    QuestionnaireValidationError,
    apply_reverse_key,
    order_items,
    validate_answer_value,
)
from algo_analyze.question_calculating import comprehensive_verdict, to_json_data
from ai.preference.breed_recommendation import recommend_breeds_ai

# 답변 딕셔너리를 문항 순서대로 리스트 변환 -> 알고리즘 계산 + AI 견종 추천 -> JSON 반환
async def compute_questionnaire_result(payload: QuestionnaireComputedRequest):
    neo_list = _to_ordered_list(payload.answers.neo, "NEO")
    anger_list = _to_ordered_list(payload.answers.anger, "ANGER")
    pclr_list = _to_ordered_list(payload.answers.pclr, "PCLR")

    preference_answers = _validated_preference_answers(payload.answers.preference)
    preference_result = await recommend_breeds_ai(preference_answers)

    final = comprehensive_verdict(
        neo_a=neo_list,
        anger_a=anger_list,
        pclr_a=pclr_list,
    )

    data = to_json_data(final)

    return {
        "applicant_id": payload.applicant_id,
        "personalityAnalysis": data["personalityAnalysis"],
        "verdict": data["verdict"],

        "preferenceMatching": preference_result,

        "raw_ordered_scores": {
            "NEO": neo_list,
            "PREF": preference_answers,
            "ANGER": anger_list,
            "PCLR": pclr_list,
        },
    }

# PREF 답변 검증
def _validated_preference_answers(values: dict) -> dict:
    result: dict = {}
    for key in order_items("PREF"):
        raw = values.get(key)
        if raw is None:
            raise QuestionnaireValidationError(
                f"PREF의 누락된 문항: {key}",
                field="PREF",
                detail={"missing_key": key, "available_keys": list(values.keys())},
            )
        if key in PREF_LIKERT_KEYS:
            if not isinstance(raw, int) or not (1 <= raw <= 5):
                raise QuestionnaireValidationError(
                    f"PREF {key} 값은 1~5 사이의 정수여야 합니다. 입력값: {raw}",
                    field="PREF",
                    detail={"key": key, "value": raw, "allowed_range": [1, 5]},
                )
        else:
            if raw not in PREF_CHOICES.get(key, []):
                raise QuestionnaireValidationError(
                    f"PREF {key} 값은 {PREF_CHOICES.get(key, [])} 중 하나여야 합니다. 입력값: {raw}",
                    field="PREF",
                    detail={"key": key, "value": raw, "allowed": PREF_CHOICES.get(key, [])},
                )
        result[key] = raw
    return result

# List 문항 순서 정리
def _to_ordered_list(values: dict, test: str) -> list[int]:
    result = []
    for key in order_items(test):
        raw = values.get(key)
        if raw is None:
            # 딕셔너리에 키가 아예 없으면 누락된 문항이다.
            raise QuestionnaireValidationError(
                f"{test}의 누락된 문항: {key}",
                field=test,
                detail={"missing_key": key, "available_keys": list(values.keys())},
            )
        validated = validate_answer_value(raw, test)
        scored = apply_reverse_key(validated, key, test)
        result.append(scored)
    return result