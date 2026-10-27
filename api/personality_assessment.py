from fastapi import APIRouter

from schemas.questionnaire import (
    AdoptionScoreResponse,
    QuestionnaireComputedRequest,
)
from services.assessment.questionnaire_scoring import compute_questionnaire_result

# 알고리즘 채점 API (AI 미사용)
# 프론트 flat 형식({"neo","pref","anger","pclr"})을 받아 내부에서 4개 검사를
# 전부 채점/저장하고, 프론트에는 점수 요약 + 이후 면접/최종 결과에 쓸
# assessment_id를 반환한다.
# 응답: {"neo", "anger", "pclr", "pref", "total", "assessment_id"}
scoring_router = APIRouter()


@scoring_router.post("", response_model=AdoptionScoreResponse)
async def create_assessment(payload: QuestionnaireComputedRequest) -> AdoptionScoreResponse:
    computed = await compute_questionnaire_result(payload)
    return AdoptionScoreResponse(
        **computed.scoreSummary.model_dump(),
        assessment_id=computed.assessment_id,
    )