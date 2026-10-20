from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.session import InterviewSession, InterviewTurn
from repositories import session_repository
from schemas.session import (
    ConversationMessage,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionLookupResponse,
    SessionSaveRequest,
    SessionSaveResponse,
)
from services.session_errors import SessionOwnerMismatchError

# 실제 저장/조회는 repositories/session_repository에 있음.


# 프론트 flat 형식 등에서 applicant_id 없이 온 요청은 "unknown"으로 채워질 수 있다.
# "unknown"은 실제 사용자 식별자가 아니므로 소유자/인덱스 계산에서는 None으로 본다.
def normalize_applicant_id(applicant_id: Optional[str]) -> Optional[str]:
    if applicant_id and applicant_id.strip() and applicant_id != "unknown":
        return applicant_id
    return None


# 세션 소유권 검증.
# 양쪽에 실제 applicant_id가 있을 때 다르면 다른 사용자의 세션을 건드리는 요청이므로 거부한다.
def check_session_owner(session: InterviewSession, applicant_id: Optional[str]) -> None:
    request_owner = normalize_applicant_id(applicant_id)
    session_owner = normalize_applicant_id(session.applicant_id)
    if request_owner and session_owner and session_owner != request_owner:
        raise SessionOwnerMismatchError(
            f"session_id={session.session_id}는 applicant_id={session_owner}의 세션입니다. "
            f"요청 applicant_id={request_owner}"
        )


# 세션에 applicant_id가 비어 있으면 요청 값을 채운다 (기존 세션 승계).
def _fill_owner(session: InterviewSession, applicant_id: Optional[str]) -> None:
    owner = normalize_applicant_id(applicant_id)
    if owner and not normalize_applicant_id(session.applicant_id):
        session.applicant_id = owner


# 세션을 저장
async def save_session(
    session: InterviewSession,
    ttl_seconds: int = session_repository.SESSION_TTL_SECONDS,
    sync_active: bool = True,
) -> None:
    await session_repository.save_session(session, ttl_seconds, sync_active)


# session_id로 세션을 가져옴. 없으면 None.
async def get_session(session_id: str) -> Optional[InterviewSession]:
    return await session_repository.find_session(session_id)


# applicant_id -> 현재 진행 중인 세션을 조회
async def get_active_session(applicant_id: str) -> Optional[InterviewSession]:
    owner = normalize_applicant_id(applicant_id)
    if not owner:
        return None
    session_id = await session_repository.find_active_session_id(owner)
    if not session_id:
        return None
    session = await get_session(session_id)
    if session is None:
        return None
    # 인덱스가 잘못된 세션을 가리키는 경우 다른 사용자의 데이터를 노출하지 않는다.
    session_owner = normalize_applicant_id(session.applicant_id)
    if session_owner and session_owner != owner:
        return None
    return session


# 새 세션을 발급한다.
# 같은 applicant_id로 동시에 요청이 와도 Redis SET NX로 한 세션만 활성 세션이 된다.
async def create_session(
    applicant_id: Optional[str] = None,
    force_new: bool = False,
) -> tuple[InterviewSession, bool]:
    owner = normalize_applicant_id(applicant_id)

    if owner and not force_new:
        existing = await get_active_session(owner)
        if existing is not None:
            return existing, False

    session = InterviewSession(applicant_id=owner)

    # applicant_id가 없으면 인덱스 없이 새 세션만 만든다.
    if not owner:
        return session, True

    # 세션 본문을 먼저 저장하고, 인덱스는 NX로 선점한다.
    await session_repository.save_session(session, sync_active=False)

    if force_new:
        await session_repository.set_active_session(owner, session.session_id)
        return session, True

    claimed = await session_repository.claim_active_session(
        owner, session.session_id
    )
    if claimed:
        return session, True

    # 동시 요청 경쟁에서 졌다. 먼저 인덱스를 차지한 세션을 사용한다.
    existing_id = await session_repository.find_active_session_id(owner)
    if existing_id:
        existing = await get_session(existing_id)
        if existing is not None:
            await session_repository.delete_session(session.session_id)
            return existing, False

    # 인덱스가 사라진 예외 상황: 이 세션을 활성 세션으로 복구한다.
    await session_repository.set_active_session(owner, session.session_id)
    return session, True


# 세션이 없으면 새로 만듬 / 반환.
# - session_id가 있으면 그 세션을 우선 사용
# - 없으면 applicant_id의 진행 중 세션을 재사용
# - 둘 다 없으면 새 세션
async def get_or_create_session(
    session_id: Optional[str] = None,
    applicant_id: Optional[str] = None,
    force_new: bool = False,
) -> tuple[InterviewSession, bool]:
    owner = normalize_applicant_id(applicant_id)

    if session_id:
        existing = await get_session(session_id)
        if existing is not None:
            check_session_owner(existing, owner)
            _fill_owner(existing, owner)
            return existing, False

        # session_id가 만료/삭제됐다면 진행 중인 세션을 재사용하거나
        # SET NX로 새 세션을 하나만 발급한다.
        # (기존에는 새 UUID를 반환했고, 프론트가 previous_turns로 복구하는 흐름을 유지)
        if owner:
            return await create_session(owner)
        return InterviewSession(), True

    if owner and not force_new:
        existing = await get_active_session(owner)
        if existing is not None:
            return existing, False

    if owner:
        return await create_session(owner, force_new=force_new)

    return InterviewSession(), True


# 세션을 무조건 가져옴. 없으면 None을 반환
async def require_session(session_id: str) -> Optional[InterviewSession]:
    return await get_session(session_id)


# 최초 세션 발급 API 본체
async def create_user_session(payload: SessionCreateRequest) -> SessionCreateResponse:
    session, created = await create_session(
        applicant_id=payload.applicant_id,
        force_new=payload.force_new,
    )
    return SessionCreateResponse(
        session_id=session.session_id,
        applicant_id=payload.applicant_id,
        reused=not created,
        expires_in=session_repository.SESSION_TTL_SECONDS,
    )


# applicant_id -> 현재 session_id 읽기 전용 조회.
# 세션이 없으면 exists=False를 돌려주고 새로 발급하지 않는다 (발급은 POST /session).
async def lookup_session_by_applicant(applicant_id: str) -> SessionLookupResponse:
    session = await get_active_session(applicant_id)
    if session is None:
        return SessionLookupResponse(applicant_id=applicant_id, exists=False)
    return SessionLookupResponse(
        applicant_id=applicant_id,
        exists=True,
        session_id=session.session_id,
    )


# role/message 대화 목록을 질문/답변 턴으로 묶는다.
def turns_from_messages(messages: List[ConversationMessage]) -> List[InterviewTurn]:
    turns: List[InterviewTurn] = []
    for msg in messages:
        text = (msg.message or "").strip()
        if not text:
            continue
        if msg.role == "ai":
            turns.append(InterviewTurn(question=text))
        elif msg.role == "user" and turns:
            last = turns[-1]
            if last.answer is None:
                last.answer = text
    return turns


# 저장 전용 API 본체: JSON 요청 -> 세션 조회/생성 -> role/message 턴 변환 -> append 저장
async def save_messages_to_session(payload: SessionSaveRequest) -> SessionSaveResponse:
    session, created = await get_or_create_session(
        payload.session_id,
        payload.applicant_id,
    )
    _fill_owner(session, payload.applicant_id)

    # 기존 세션의 마지막 미답변 질문에 user 답변을 먼저 채운다 (질문-답변 유실 방지)
    if session.history and not created:
        first_user = next((m for m in payload.messages if m.role == "user"), None)
        last_turn = session.history[-1]
        if first_user and first_user.message and last_turn.answer is None:
            last_turn.answer = first_user.message
            payload = payload.model_copy(
                update={"messages": [m for m in payload.messages if m is not first_user]}
            )

    new_turns = turns_from_messages(payload.messages)
    session.history.extend(new_turns)
    await save_session(session)

    return SessionSaveResponse(
        session_id=session.session_id,
        turn_count=len(session.history),
        saved_message_count=len(payload.messages),
        notes=(
            "새 세션을 생성하고 저장했습니다."
            if created
            else "기존 세션에 대화를 추가 저장했습니다."
        ),
    )


# 질문/답변 1턴 추가 -> 저장
async def append_turn_to_session(session: InterviewSession, turn: InterviewTurn) -> InterviewSession:
    session.history.append(turn)
    await save_session(session)
    return session


# LLM 프롬프트를 위한 JSON 객체: role/message 형태의 대화 기록
#  - role: "ai"(질문) / "user"(답변) / "none"(아직 답변 없음)
def history_object(history: List[InterviewTurn], max_turns: int = 12) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []
    for turn in history[-max_turns * 2:]:
        messages.append({"role": "ai", "message": turn.question})
        if turn.answer:
            messages.append({"role": "user", "message": turn.answer})
        else:
            messages.append({"role": "none", "message": "(아직 답변 없음)"})
    return {
        "conversation": {
            "messages": messages,
            "turnCount": len(history),
            "note": "role이 'none'인 발화는 아직 답변을 기다리는 질문이다.",
        }
    }


# [Q1]/[A1] 형태의 텍스트 요약이 필요할 때 사용
def summary_from_history(history: List[InterviewTurn], max_turns: int = 12) -> str:
    if not history:
        return "아직 이전 질문이 없습니다."

    lines: List[str] = []
    for i, turn in enumerate(history[-max_turns:], start=1):
        question = turn.question
        answer = turn.answer or "답변 없음"
        lines.append(f"[Q{i}] {question}\n[A{i}] {answer}")
    return "\n\n".join(lines)


# 세션 삭제 (applicant_id 인덱스도 함께 정리)
async def clear_session(session_id: str) -> bool:
    session = await get_session(session_id)
    if session is None:
        return False
    await session_repository.delete_session(session_id)
    if session.applicant_id:
        await session_repository.delete_active_session(session.applicant_id, session_id)
    return True


# 세션 상태 요약
async def session_info(session_id: str) -> Dict[str, Any]:
    session = await get_session(session_id)
    if session is None:
        return {
            "session_id": session_id,
            "exists": False,
            "turn_count": 0,
            "recent_turns": [],
        }

    assessment = session.assessment
    return {
        "session_id": session.session_id,
        "applicant_id": session.applicant_id,
        "exists": True,
        "assessment_id": assessment.assessment_id,
        "has_assessment": bool(assessment.assessment_id),
        "tests_available": bool(assessment.neo or assessment.anger or assessment.pclr),
        "preference_available": bool(assessment.preference),
        "personality_analysis_available": bool(assessment.personality_analysis),
        "turn_count": len(session.history),
        "recent_turns": session.history[-6:],  # 확인용으로 최근 6턴만 담는다
    }


# applicant_id로 현재 세션 상태를 조회. 일반 백엔드가 session_id를 저장하지 않아도 된다.
async def session_info_by_applicant(applicant_id: str) -> Dict[str, Any]:
    session = await get_active_session(applicant_id)
    if session is None:
        return {
            "applicant_id": applicant_id,
            "exists": False,
            "turn_count": 0,
            "recent_turns": [],
        }
    info = await session_info(session.session_id)
    info["applicant_id"] = applicant_id
    return info
