from fastapi import APIRouter, HTTPException, Query

from schemas.interview import (
    FirstQuestionRequest,
    FollowUpRequest,
    InterviewFinalRequest,
    InterviewFinalResponse,
    InterviewResponse,
)
from schemas.session import (
    SessionCreateRequest,
    SessionCreateResponse,
    SessionLookupResponse,
    SessionSaveRequest,
    SessionSaveResponse,
)
from services.interview.feedback import generate_final_feedback
from services.interview.first_question import generate_first_question
from services.interview.follow_up import generate_follow_up_question
from services.interview.session import (
    create_user_session,
    get_active_session,
    get_session,
    lookup_session_by_applicant,
    save_messages_to_session,
    session_info,
    session_info_by_applicant,
)
from services.session_errors import SessionOwnerMismatchError

router = APIRouter()


def _raise_session_error(error: Exception) -> None:
    if isinstance(error, SessionOwnerMismatchError):
        raise HTTPException(status_code=403, detail=str(error))
    raise error


# 최초 통합 세션 발급.
# 같은 applicant_id로 다시 호출하면 진행 중인 세션을 재사용한다.
@router.post("/session", response_model=SessionCreateResponse)
async def create_interview_session(payload: SessionCreateRequest) -> SessionCreateResponse:
    return await create_user_session(payload)


# applicant_id -> 현재 session_id 읽기 전용 조회.
# 세션 발급은 POST /session만 담당한다. 없는 applicant_id를 조회하면
# exists=false를 돌려주고 새 세션을 만들지 않는다.
@router.get("/session", response_model=SessionLookupResponse)
async def lookup_session_by_applicant_route(
    applicant_id: str = Query(..., min_length=1, description="사용자 식별자"),
) -> SessionLookupResponse:
    return await lookup_session_by_applicant(applicant_id)


# 첫 번째 질문 생성
# session_id가 있으면 그 통합 세션(검사지 + 면접)을 사용하고,
# 없으면 applicant_id의 진행 중 세션을 재사용하거나 새로 발급한다.
@router.post("/questions/first", response_model=InterviewResponse)
async def first_question_route(payload: FirstQuestionRequest) -> InterviewResponse:
    try:
        return await generate_first_question(payload)
    except SessionOwnerMismatchError as e:
        _raise_session_error(e)


# 후속 질문 생성
# Redis에 저장된 session_id의 질문/답안 이력을 LLM 프롬프트에 넣어 생성
@router.post("/questions/follow-up", response_model=InterviewResponse)
async def follow_up_question_route(payload: FollowUpRequest) -> InterviewResponse:
    try:
        return await generate_follow_up_question(payload)
    except SessionOwnerMismatchError as e:
        _raise_session_error(e)


# 면접 대화(role/message)를 통합 세션에 저장하는 전용 API
# session_id가 없으면 새로 발급하고, 있으면 그 세션에 턴을 append힘
@router.post("/session/save", response_model=SessionSaveResponse)
async def save_interview_session(payload: SessionSaveRequest) -> SessionSaveResponse:
    try:
        return await save_messages_to_session(payload)
    except SessionOwnerMismatchError as e:
        _raise_session_error(e)


# applicant_id로 현재 통합 세션을 조회.
# 일반 백엔드가 session_id를 저장하지 않아도 이 경로로 찾을 수 있다.
@router.get("/session/applicant/{applicant_id}")
async def get_interview_session_by_applicant(applicant_id: str) -> dict:
    return await session_info_by_applicant(applicant_id)


# 면접 세션 상태 - 진행 턴 수, 최근 기록, 검사지 저장 여부
@router.get("/session/{session_id}")
async def get_interview_session(session_id: str) -> dict:
    return await session_info(session_id)


# 최종 피드백 (통합 세션이 아닌 예전 면접 전용 세션은 생성 후 삭제)
@router.post("/finalize", response_model=InterviewFinalResponse)
async def finalize_interview(payload: InterviewFinalRequest) -> InterviewFinalResponse:
    if not payload.session_id and not payload.applicant_id:
        raise HTTPException(
            status_code=400,
            detail="session_id 또는 applicant_id 중 하나는 필요합니다.",
        )

    session_id = payload.session_id
    if not session_id or await get_session(session_id) is None:
        active = await get_active_session(payload.applicant_id)
        if active is not None:
            session_id = active.session_id
        elif not session_id:
            session_id = payload.applicant_id

    try:
        return await generate_final_feedback(
            session_id=session_id,
            applicant_id=payload.applicant_id,
            extra_note=payload.extra_note,
            profile=payload.profile,
            personality=payload.personality,
        )
    except SessionOwnerMismatchError as e:
        _raise_session_error(e)
