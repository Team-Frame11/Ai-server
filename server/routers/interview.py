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
@router.post("/questions/first")
def first_question_route(payload: InterviewRequest) -> InterviewResponse:
    return generate_first_question(payload)

# 후속 질문 생성
@router.post("/questions/follow-up")
def follow_up_question_route(payload: InterviewRequest) -> InterviewResponse:
    return generate_follow_up_question(payload)

# 지원자 면접 세션 상태 - 진행 턴 수, 최근 기록
@router.get("/session/{applicant_id}")
def get_interview_session(applicant_id: str) -> dict:
    return session_info(applicant_id)

# 최종 피드백
@router.post("/finalize")
def finalize_interview(payload: InterviewFinalRequest) -> InterviewFinalResponse:
    return generate_final_feedback(
        payload.applicant_id,
        extra_note=payload.extra_note,
    )