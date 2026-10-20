from models.assessment import AssessmentRecord
from models.session import InterviewSession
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
from services.interview.session import (
    check_session_owner,
    create_session,
    get_session,
    normalize_applicant_id,
)
from services.recommendation.preference_matching import preference_fit_score

async def compute_questionnaire_result(
    payload: QuestionnaireComputedRequest,
) -> QuestionnaireComputedResponse:
    # flat 프론트 형식에는 applicant_id가 없을 수 있다 (저장 키는 문자열이어야 함)
    applicant_id = payload.applicant_id or "unknown"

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

    # 검사지와 AI 면접을 하나의 session_id로 묶는다.
    # session_id가 이미 있으면 그 세션에 검사 결과를 합쳐 저장하고,
    # 없으면 applicant_id의 진행 중 세션을 재사용하거나 새 세션을 발급한다.
    session = await _resolve_assessment_session(payload.session_id, applicant_id)

    record = AssessmentRecord(
        assessment_id=session.session_id,
        session_id=session.session_id,
        applicant_id=applicant_id,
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
        applicant_id=applicant_id,
        session_id=session.session_id,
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


# 검사 제출 시 사용할 통합 세션을 찾거나 만든다.
async def _resolve_assessment_session(
    session_id: str | None,
    applicant_id: str,
) -> InterviewSession:
    owner = normalize_applicant_id(applicant_id)

    if session_id:
        session = await get_session(session_id)
        if session is not None:
            check_session_owner(session, owner)
            if owner and not normalize_applicant_id(session.applicant_id):
                session.applicant_id = owner
            return session
        # 최초 발급된 session_id가 Redis에 아직 없거나 만료된 경우:
        # 요청받은 ID를 그대로 세션 키로 사용해 복구한다.
        return InterviewSession(session_id=session_id, applicant_id=owner)

    if owner:
        # 동시에 같은 지원자가 검사를 제출해도 SET NX로 한 세션만 활성화한다.
        session, _ = await create_session(owner)
        check_session_owner(session, owner)
        return session

    return InterviewSession()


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