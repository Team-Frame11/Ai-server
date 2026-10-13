from typing import Dict, List

from fastapi import APIRouter, HTTPException

from schemas.assessment import FinalFeedbackRequest, FinalFeedbackResponse
from schemas.questionnaire import (
    QuestionnaireComputedRequest,
    QuestionnaireComputedResponse,
    QuestionnaireItemsItem,
    QuestionnaireItemsResponse,
)
from services.assessment.final_feedback import AssessmentNotFoundError, run_final_feedback
from services.assessment.questionnaire import (
    REVERSE_ITEMS,
    SCALE,
    TEST_ORDER,
    all_questionnaire_items,
)
from services.assessment.questionnaire_scoring import compute_questionnaire_result

router = APIRouter()

assessment_router = router


# 4개 검사지 답안을 한 번에 받아 채점하고 결과를 저장함 (LLM 미사용)
@router.post("/questionnaire/compute", response_model=QuestionnaireComputedResponse)
async def questionnaire_compute(payload: QuestionnaireComputedRequest) -> QuestionnaireComputedResponse:
    return await compute_questionnaire_result(payload)


@router.post("/test-result", response_model=FinalFeedbackResponse)
async def final_feedback(payload: FinalFeedbackRequest) -> FinalFeedbackResponse:
    try:
        return await run_final_feedback(payload)
    except AssessmentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


# 프론트가 검사를 그릴 때 쓸 문항 목록을 내려줌
@router.get("/questionnaire/items", response_model=QuestionnaireItemsResponse)
def questionnaire_items_endpoint() -> QuestionnaireItemsResponse:
    tests: Dict[str, List[QuestionnaireItemsItem]] = {}
    for test, items in all_questionnaire_items().items():
        tests[test] = [QuestionnaireItemsItem(key=key, text=text) for key, text in items]

    return QuestionnaireItemsResponse(
        tests=tests,
        test_order=TEST_ORDER,
        scales=SCALE,
        reverse_items=REVERSE_ITEMS,
    )
