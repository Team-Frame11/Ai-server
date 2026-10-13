from fastapi import APIRouter

from schemas.interview import (
    FirstQuestionRequest,
    FollowUpRequest,
    InterviewFinalRequest,
    InterviewFinalResponse,
    InterviewResponse,
)
from schemas.session import SessionSaveRequest, SessionSaveResponse
from services.interview.feedback import generate_final_feedback
from services.interview.first_question import generate_first_question
from services.interview.follow_up import generate_follow_up_question
from services.interview.session import save_messages_to_session, session_info

router = APIRouter()

# 첫 번째 질문 생성
# applicant_id + 3가지 검사(NEO/ANGER/PCLR) 답안 + 프로필만 받음
# 첫 질문이므로 이전 질문/답변(current_answer)은 존재하지 않음
@router.post("/questions/first", response_model=InterviewResponse)
async def first_question_route(payload: FirstQuestionRequest) -> InterviewResponse:
    return await generate_first_question(payload)

# 후속 질문 생성
# Redis에 저장된 session_id의 질문/답안 이력을 LLM 프롬프트에 넣어 생성
@router.post("/questions/follow-up", response_model=InterviewResponse)
async def follow_up_question_route(payload: FollowUpRequest) -> InterviewResponse:
    return await generate_follow_up_question(payload)

# 면접 대화(role/message)를 Redis에 저장하는 전용 API
# session_id가 없으면 새로 발급하고, 있으면 그 세션에 턴을 append힘
@router.post("/session/save", response_model=SessionSaveResponse)
async def save_interview_session(payload: SessionSaveRequest) -> SessionSaveResponse:
    return await save_messages_to_session(payload)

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
