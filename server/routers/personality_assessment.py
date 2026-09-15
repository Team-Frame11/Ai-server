from typing import Dict, List

from fastapi import APIRouter
from pydantic import BaseModel

from server.schemas.assessment import PersonalityTestRequest, PersonalityTestResponse
from server.schemas.questionnaire import (
    QuestionnaireComputedRequest,
    QuestionnaireComputedResponse,
)
from server.services.questionnaire import (
    SCALE,
    REVERSE_ITEMS,
    all_questionnaire_items,
)
from server.services.personality_scoring import run_personality_assessment
from server.services.questionnaire_scoring import compute_questionnaire_result

router = APIRouter()

assessment_router = router

@router.post("/test-result", response_model=PersonalityTestResponse)
async def personality_test_result(payload: PersonalityTestRequest) -> PersonalityTestResponse:
    return await run_personality_assessment(payload)


@router.post("/questionnaire/compute", response_model=QuestionnaireComputedResponse)
async def questionnaire_compute(payload: QuestionnaireComputedRequest) -> QuestionnaireComputedResponse:
    return await compute_questionnaire_result(payload)


class QuestionnaireItemsItem(BaseModel):
    key: str
    text: str


class QuestionnaireItemsResponse(BaseModel):
    tests: Dict[str, List[QuestionnaireItemsItem]]
    scales: Dict[str, int]
    reverse_items: Dict[str, List[str]]


@router.get("/questionnaire/items", response_model=QuestionnaireItemsResponse)
def questionnaire_items_endpoint() -> QuestionnaireItemsResponse:
    tests: Dict[str, List[QuestionnaireItemsItem]] = {}
    for test, items in all_questionnaire_items().items():
        tests[test] = [QuestionnaireItemsItem(key=key, text=text) for key, text in items]

    return QuestionnaireItemsResponse(
        tests=tests,
        scales=SCALE,
        reverse_items=REVERSE_ITEMS,
    )