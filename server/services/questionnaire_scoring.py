from server.schemas.assessment import PersonalityRecommendationRequest
from server.schemas.questionnaire import (
    QuestionnaireComputedRequest,
    QuestionnaireComputedResponse,
)
from server.services.questionnaire import (
    PREF_CHOICES,
    PREF_LIKERT_KEYS,
    QuestionnaireValidationError,
    apply_reverse_key,
    order_items,
    validate_answer_value,
)
from server.services.personality_recommendation import run_personality_recommendation
from algo.question_calculating import comprehensive_verdict, to_json_data

async def compute_questionnaire_result(
    payload: QuestionnaireComputedRequest,
) -> QuestionnaireComputedResponse:
    # 4개 검사지 채점 (검증 + 문항 순서 정렬 + 역문항 반영)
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

    # 성격 도출 + 성격 기반 견종 추천
    personality = await run_personality_recommendation(
        PersonalityRecommendationRequest(
            applicant_id=payload.applicant_id,
            neo=neo_list,
            anger=anger_list,
            pclr=pclr_list,
            preference=preference_answers,
            session_id=payload.session_id,
            previous_turns=payload.previous_turns,
            profile=payload.profile,
        )
    )

    return QuestionnaireComputedResponse(
        applicant_id=payload.applicant_id,
        personalityAnalysis=data["personalityAnalysis"],
        personalityAnalysisAI=personality.personalityAnalysis,
        verdict=data["verdict"],
        breedRecommendation=personality.breedRecommendation,
        raw_ordered_scores={
            "NEO": neo_list,
            "PREF": preference_answers,
            "ANGER": anger_list,
            "PCLR": pclr_list,
        },
        sources_used=personality.sources_used,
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