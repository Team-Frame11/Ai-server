from models.assessment import AssessmentRecord
from schemas.questionnaire import (
    QuestionnaireComputedRequest,
    QuestionnaireComputedResponse,
)
from services.assessment.assessment_store import save_assessment
from services.assessment.questionnaire import (
    PREF_CHOICES,
    PREF_LIKERT_KEYS,
    QuestionnaireValidationError,
    apply_reverse_key,
    order_items,
    validate_answer_value,
)
from services.assessment.scoring_rules import comprehensive_verdict, to_json_data

async def compute_questionnaire_result(
    payload: QuestionnaireComputedRequest,
) -> QuestionnaireComputedResponse:
    # 채점
    neo_list = _to_ordered_list(payload.answers.neo, "NEO")
    anger_list = _to_ordered_list(payload.answers.anger, "ANGER")
    pclr_list = _to_ordered_list(payload.answers.pclr, "PCLR")
    preference_answers = _validated_preference_answers(payload.answers.preference)

    # 입양 적합성 판정 (알고리즘)
    final = comprehensive_verdict(
        neo_a=neo_list,
        anger_a=anger_list,
        pclr_a=pclr_list,
    )
    data = to_json_data(final)

    # 채점 결과를 저장해 두고 assessment_id를 돌려줌
    # AI 최종 피드백은 이 id로 나중에 따로 요청
    record = AssessmentRecord(
        applicant_id=payload.applicant_id,
        neo=neo_list,
        anger=anger_list,
        pclr=pclr_list,
        preference=preference_answers,
        profile=payload.profile.model_dump() if payload.profile is not None else None,
    )
    await save_assessment(record)

    return QuestionnaireComputedResponse(
        applicant_id=payload.applicant_id,
        assessment_id=record.assessment_id,
        personalityAnalysis=data["personalityAnalysis"],
        verdict=data["verdict"],
        preference=preference_answers,
        raw_ordered_scores={
            "NEO": neo_list,
            "PREF": preference_answers,
            "ANGER": anger_list,
            "PCLR": pclr_list,
        },
    )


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
            if isinstance(raw, bool) or not isinstance(raw, int) or not (1 <= raw <= 5):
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
            raise QuestionnaireValidationError(
                f"{test}의 누락된 문항: {key}",
                field=test,
                detail={"missing_key": key, "available_keys": list(values.keys())},
            )
        validated = validate_answer_value(raw, test)
        scored = apply_reverse_key(validated, key, test)
        result.append(scored)
    return result