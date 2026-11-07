from fastapi import APIRouter, HTTPException

from schemas.interview import (
    FirstQuestionRequest,
    FollowUpRequest,
    InterviewResultRequest,
    InterviewResultResponse,
)
from schemas.interview_flow import InterviewFlowResponse
from services.assessment.assessment_store import AssessmentNotFoundError
from services.interview.first_question import generate_first_question
from services.interview.follow_up import generate_follow_up_question
from services.interview.flow import InterviewCompletedError, build_interview_result
from services.recommendation.preference_matching import PreferenceValidationError

router = APIRouter()


def _raise_flow_error(error: Exception) -> None:
    if isinstance(error, AssessmentNotFoundError):
        raise HTTPException(status_code=404, detail=str(error))
    if isinstance(error, InterviewCompletedError):
        raise HTTPException(status_code=409, detail=str(error))
    raise error


# 첫 번째 질문 생성
# assessment_id(설문 제출 때 발급)로 Redis의 설문 답안 + 프로필을 꺼내
# 첫 질문을 만들고, 응답에 assessment_id를 다시 담아 준다.
# 9문항이 이미 끝난 세션이면 409로 최종 결과 엔드포인트를 안내한다.
@router.post("/questions/first", response_model=InterviewFlowResponse)
async def first_question_route(
    payload: FirstQuestionRequest,
) -> InterviewFlowResponse:
    try:
        return await generate_first_question(payload)
    except (AssessmentNotFoundError, InterviewCompletedError) as e:
        _raise_flow_error(e)


# 후속 질문 생성
# Redis에 저장된 assessment_id의 설문/프로필/질문·답변 이력을 LLM 프롬프트에 넣어 생성.
# 9번째 질문 응답에는 end=true가 담긴다.
@router.post("/questions/follow-up", response_model=InterviewFlowResponse)
async def follow_up_question_route(
    payload: FollowUpRequest,
) -> InterviewFlowResponse:
    try:
        return await generate_follow_up_question(payload)
    except (AssessmentNotFoundError, InterviewCompletedError) as e:
        _raise_flow_error(e)


# 최종 결과: 최종 피드백 문장 + 견종 추천을 한 번에 돌려준다.
# 면접(9문항)이 끝난 뒤 프론트가 이 API 한 번만 호출하면 된다.
@router.post("/result", response_model=InterviewResultResponse)
async def interview_result_route(
    payload: InterviewResultRequest,
) -> InterviewResultResponse:
    try:
        return await build_interview_result(payload)
    except (AssessmentNotFoundError, InterviewCompletedError) as e:
        _raise_flow_error(e)
    except PreferenceValidationError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": str(e), "field": e.field, "validation_detail": e.detail},
        )
