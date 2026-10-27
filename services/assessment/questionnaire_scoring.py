from models.assessment import AssessmentRecord
from schemas.questionnaire import (
    AdoptionScoreSummary,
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
from services.assessment.scoring_rules import (
    comprehensive_verdict,
    simple_adoption_summary,
    to_json_data,
)
from services.recommendation.preference_matching import preference_fit_score

async def compute_questionnaire_result(
    payload: QuestionnaireComputedRequest,
) -> QuestionnaireComputedResponse:
    # 채점
    neo_list = _to_ordered_list(payload.neo, "NEO")
    anger_list = _to_ordered_list(payload.anger, "ANGER")
    pclr_list = _to_ordered_list(payload.pclr, "PCLR")
    preference_answers = _validated_preference_answers(payload.pref)

    # 입양 적합성 판정 (알고리즘)
    final = comprehensive_verdict(
        neo_a=neo_list,
        anger_a=anger_list,
        pclr_a=pclr_list,
    )
    data = to_json_data(final)
    # PREF까지 포함한 간단 점수 요약 (pref = 최우선 견종 적합도)
    summary = {
        **simple_adoption_summary(final),
        "pref": preference_fit_score(preference_answers),
    }

    # 제출할 때마다 새 assessment_id를 발급하고, 설문/면접/최종 결과를
    # 이 키 하나에 모아 저장한다.
    record = AssessmentRecord(
        neo=neo_list,
        anger=anger_list,
        pclr=pclr_list,
        preference=preference_answers,
        raw_answers={
            "neo": dict(payload.neo),
            "pref": dict(payload.pref),
            "anger": dict(payload.anger),
            "pclr": dict(payload.pclr),
        },
        profile=payload.profile.model_dump() if payload.profile is not None else None,
    )
    await save_assessment(record)

    return QuestionnaireComputedResponse(
        assessment_id=record.assessment_id,
        personalityAnalysis=data["personalityAnalysis"],
        verdict=data["verdict"],
        scoreSummary=AdoptionScoreSummary(**summary),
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
            choices = PREF_CHOICES.get(key, [])
            # 프론트엔드는 선택지를 1번부터의 옵션 번호(1, 2, ...)로 보낼 수 있다
            if isinstance(raw, int) and not isinstance(raw, bool):
                if 1 <= raw <= len(choices):
                    raw = choices[raw - 1]
            if raw not in choices:
                raise QuestionnaireValidationError(
                    f"PREF {key} 값은 {choices} 중 하나(또는 옵션 번호 1~{len(choices)})여야 합니다. 입력값: {raw}",
                    field="PREF",
                    detail={"key": key, "value": raw, "allowed": choices},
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
