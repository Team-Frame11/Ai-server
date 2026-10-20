from fastapi import APIRouter, HTTPException

from schemas.assessment import FinalFeedbackRequest, FinalFeedbackResponse
from schemas.questionnaire import (
    AdoptionScoreResponse,
    QuestionnaireComputedRequest,
)
from services.assessment.final_feedback import AssessmentNotFoundError, run_final_feedback
from services.assessment.questionnaire_scoring import compute_questionnaire_result
from services.session_errors import SessionOwnerMismatchError

router = APIRouter()

assessment_router = router

# 알고리즘 채점 API (AI 미사용)
# 프론트 flat 형식({"neo","pref","anger","pclr"})을 받아 내부에서 4개 검사를
# 전부 채점/저장하고, 프론트에는 점수 요약 + 통과 여부 + session_id를 반환한다.
# 검사지와 AI 면접은 session:{session_id} 하나에 함께 저장된다.
# 응답: {"session_id", "assessment_id", "neo", "anger", "pclr", "pref", "total"}
scoring_router = APIRouter()


@scoring_router.post("", response_model=AdoptionScoreResponse)
async def create_assessment(payload: QuestionnaireComputedRequest) -> AdoptionScoreResponse:
    try:
        computed = await compute_questionnaire_result(payload)
    except SessionOwnerMismatchError as e:
        raise HTTPException(status_code=403, detail=str(e))
    return AdoptionScoreResponse(
        session_id=computed.session_id,
        assessment_id=computed.assessment_id,
        **computed.scoreSummary.model_dump(),
    )


@router.post("/test-result", response_model=FinalFeedbackResponse)
async def final_feedback(payload: FinalFeedbackRequest) -> FinalFeedbackResponse:
    try:
        return await run_final_feedback(payload)
    except SessionOwnerMismatchError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except AssessmentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
