from server.schemas.questionnaire import QuestionnaireComputedRequest
from server.services.questionnaire import (
    SCALE,
    QuestionnaireValidationError,
    apply_reverse_key,
    order_items,
    validate_answer_value,
)
from algo_analyze.question_calculating import comprehensive_verdict, to_json_data

# 답변 딕셔너리를 문항 순서대로 리스트 변환 -> question_calculating.py 계산 -> JSON 반환
def compute_questionnaire_result(payload: QuestionnaireComputedRequest):
    neo_list = _to_ordered_list(payload.answers.neo, "NEO")
    disc_list = _to_ordered_list(payload.answers.disc, "DISC")
    anger_list = _to_ordered_list(payload.answers.anger, "ANGER")
    pclr_list = _to_ordered_list(payload.answers.pclr, "PCLR")

    final = comprehensive_verdict(
        neo_a=neo_list,
        disc_a=disc_list,
        anger_a=anger_list,
        pclr_a=pclr_list,
    )

    # 계산 결과를 프론트용 JSON 형태로 변환
    data = to_json_data(final)

    return {
        "applicant_id": payload.applicant_id,
        "personalityAnalysis": data["personalityAnalysis"],
        "verdict": data["verdict"],
        # 프론트가 혹시 재사용할 수 있도록, 문항 순서대로 정렬된 원점수도 돌려준다.
        "raw_ordered_scores": {
            "NEO": neo_list,
            "DISC": disc_list,
            "ANGER": anger_list,
            "PCLR": pclr_list,
        },
    }


def _to_ordered_list(values: dict, test: str) -> list[int]:
    """문항 순서(ordinal)대로 점수 배열을 만든다. 역문항도 여기서 처리한다.

    values: { 문항 키: 답변 점수 } 딕셔너리 (예: {"responsibility": 4, ...})

    하는 일:
      1. 문항이 누락됐으면 오류를 던진다.
      2. 점수가 범위를 벗어났으면 오류를 던진다.
      3. 역문항이면 점수를 뒤집는다.
      4. 순서대로 리스트에 담아 반환한다.
    """
    result = []
    for key in order_items(test):               # 문항을 정해진 순서대로 하나씩 꺼낸다
        raw = values.get(key)                   # 해당 문항의 답변 점수
        if raw is None:
            # 딕셔너리에 키가 아예 없으면 누락된 문항이다.
            raise QuestionnaireValidationError(
                f"{test}의 누락된 문항: {key}",
                field=test,
                detail={"missing_key": key, "available_keys": list(values.keys())},
            )
        validated = validate_answer_value(raw, test)   # 점수 범위 검증
        scored = apply_reverse_key(validated, key, test)  # 역문항이면 뒤집기
        result.append(scored)
    return result