from typing import Dict, List

from fastapi import APIRouter
from pydantic import BaseModel

from server.schemas.assessment import (
    PersonalityRecommendationRequest,
    PersonalityRecommendationResponse,
    PersonalityTestRequest,
    PersonalityTestResponse,
)
from server.schemas.questionnaire import (
    QuestionnaireComputedRequest,
    QuestionnaireComputedResponse,
)
from server.services.questionnaire import (
    SCALE,
    REVERSE_ITEMS,
    TEST_ORDER,
    all_questionnaire_items,
)
from server.services.personality_scoring import run_personality_assessment
from server.services.personality_recommendation import run_personality_recommendation
from server.services.questionnaire_scoring import compute_questionnaire_result

router = APIRouter()

assessment_router = router

# 3개 검사 + 프로필 -> AI 성격 분석 + 알고리즘 판정 + 성격 기반 견종 추천
@router.post("/test-result", response_model=PersonalityTestResponse)
async def personality_test_result(payload: PersonalityTestRequest) -> PersonalityTestResponse:
    return await run_personality_assessment(payload)


@router.post("/recommend", response_model=PersonalityRecommendationResponse)
async def personality_recommend(
    payload: PersonalityRecommendationRequest,
) -> PersonalityRecommendationResponse:
    """3개 검사(NEO/ANGER/PCLR) + AI 면접 기록 -> 성격 도출 -> 성격 기반 견종 추천.

    PREF 검사와 회원 상세정보는 성격 도출에서 제외하고, PREF 선호 답변은 견종 추천에만 반영한다.
    면접 기록은 session_id(Redis) 또는 previous_turns 로 받는다.
    """
    return await run_personality_recommendation(payload)


@router.post("/questionnaire/compute", response_model=QuestionnaireComputedResponse)
async def questionnaire_compute(payload: QuestionnaireComputedRequest) -> QuestionnaireComputedResponse:
    return await compute_questionnaire_result(payload)


# 검사 문항 1개 (key + 문항 텍스트)
class QuestionnaireItemsItem(BaseModel):
    key: str
    text: str


# 검사 문항 목록 응답 (문항 + 진행 순서 + 스케일 + 역문항)
class QuestionnaireItemsResponse(BaseModel):
    tests: Dict[str, List[QuestionnaireItemsItem]]
    # 검사 진행 순서: 프론트는 이 순서대로 NEO-PI → PREF → ANGER → PCLR 화면을 이어 보여줌
    test_order: List[str]
    scales: Dict[str, int]
    reverse_items: Dict[str, List[str]]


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