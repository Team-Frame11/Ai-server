from fastapi import APIRouter

from ai.question_generating.interview_first import generate_first_question
from ai.question_generating.interview_follow_up import generate_follow_up_question
from server.schemas.interview import (
    InterviewFinalRequest,
    InterviewFinalResponse,
    InterviewRequest,
    InterviewResponse,
)
from server.services.interview_session import session_info
from server.services.final_feedback import generate_final_feedback

router = APIRouter()

# 첫 번째 질문 생성
@router.post("/questions/first", response_model=InterviewResponse)
async def first_question_route(payload: InterviewRequest) -> InterviewResponse:
    return await generate_first_question(payload)

# 후속 질문 생성 (Redis 세션의 최신 이력을 읽어 갱신하면서 생성)
@router.post("/questions/follow-up", response_model=InterviewResponse)
async def follow_up_question_route(payload: InterviewRequest) -> InterviewResponse:
    return await generate_follow_up_question(payload)

# 면접 세션 상태 - 진행 턴 수, 최근 기록
@router.get("/session/{session_id}")
async def get_interview_session(session_id: str) -> dict:
    return await session_info(session_id)

# 최종 피드백 (생성 후 Redis 세션 삭제)
@router.post("/finalize", response_model=InterviewFinalResponse)
async def finalize_interview(payload: InterviewFinalRequest) -> InterviewFinalResponse:
    return await generate_final_feedback(
        session_id=payload.session_id or payload.applicant_id,
        applicant_id=payload.applicant_id,
        extra_note=payload.extra_note,
        profile=payload.profile,
        personality=payload.personality,
    )