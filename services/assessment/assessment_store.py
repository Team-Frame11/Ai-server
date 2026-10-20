from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.assessment import AssessmentRecord
from models.session import InterviewSession, InterviewTurn
from repositories import assessment_repository, session_repository
from services.interview.session import normalize_applicant_id

# assessment_id로 저장된 검사 결과를 찾지 못했거나, 필요한 부분이 이미 소비됐을 때
class AssessmentNotFoundError(ValueError):
    pass


# 예전 assessment:{id} 레코드를 통합 세션 모델로 변환한다.
def _session_to_record(session: InterviewSession) -> AssessmentRecord:
    assessment = session.assessment
    return AssessmentRecord(
        assessment_id=assessment.assessment_id or session.session_id,
        session_id=session.session_id,
        applicant_id=session.applicant_id or "unknown",
        neo=list(assessment.neo),
        anger=list(assessment.anger),
        pclr=list(assessment.pclr),
        preference=dict(assessment.preference),
        raw_answers=dict(assessment.raw_answers),
        profile=dict(assessment.profile) if assessment.profile is not None else None,
        personality_analysis=assessment.personality_analysis,
        interview_turns=[
            {"question": turn.question, "answer": turn.answer}
            for turn in session.history
        ],
        test_responses={
            key: list(values) for key, values in assessment.test_responses.items()
        },
    )


# AssessmentRecord를 통합 세션의 assessment 파트에 반영한다.
# 면접 history는 건드리지 않는다.
def _apply_record_to_session(
    session: InterviewSession,
    record: AssessmentRecord,
) -> None:
    record_owner = (
        record.applicant_id
        if record.applicant_id and record.applicant_id != "unknown"
        else None
    )
    session_owner = (
        session.applicant_id
        if session.applicant_id and session.applicant_id != "unknown"
        else None
    )
    if record_owner and not session_owner:
        session.applicant_id = record_owner

    assessment = session.assessment
    assessment.assessment_id = record.assessment_id
    assessment.neo = list(record.neo)
    assessment.anger = list(record.anger)
    assessment.pclr = list(record.pclr)
    assessment.preference = dict(record.preference)
    if record.raw_answers or not assessment.raw_answers:
        assessment.raw_answers = dict(record.raw_answers)
    assessment.profile = (
        dict(record.profile) if record.profile is not None else None
    )
    assessment.personality_analysis = record.personality_analysis
    assessment.test_responses = {
        key: list(values) for key, values in record.test_responses.items()
    }
    # 새 검사 제출이므로 소비 플래그를 초기화한다.
    assessment.tests_consumed = False
    assessment.preference_consumed = False

    # 예전 레코드에 면접 원문만 있고 세션 history가 비어 있으면 복원한다.
    if not session.history and record.interview_turns:
        session.history = [
            InterviewTurn(
                question=str(turn.get("question") or ""),
                answer=turn.get("answer"),
            )
            for turn in record.interview_turns
        ]


# 세션을 수정하기 위해 로드한다. 없으면 예전 assessment:{id} 레코드를 마이그레이션한다.
async def _load_session_for_update(assessment_id: str) -> Optional[InterviewSession]:
    session = await session_repository.find_session(assessment_id)
    if session is not None and session.assessment.assessment_id:
        return session

    legacy = await assessment_repository.find_assessment(assessment_id)
    if legacy is None:
        return session

    if session is None:
        session = InterviewSession(
            session_id=assessment_id,
            applicant_id=(
                legacy.applicant_id
                if legacy.applicant_id and legacy.applicant_id != "unknown"
                else None
            ),
        )
    _apply_record_to_session(session, legacy)
    return session


# 검사 결과를 통합 세션에 저장 (TTL 포함)
async def save_assessment(
    record: AssessmentRecord,
    ttl_seconds: int = session_repository.SESSION_TTL_SECONDS,
) -> None:
    session = await session_repository.find_session(record.assessment_id)
    if session is None:
        session = InterviewSession(
            session_id=record.assessment_id,
            applicant_id=(
                record.applicant_id
                if record.applicant_id and record.applicant_id != "unknown"
                else None
            ),
        )

    _apply_record_to_session(session, record)
    await session_repository.save_session(session, ttl_seconds)

    # 같은 id의 예전 assessment:{id} 키가 남아 있으면 stale 데이터가 되므로 정리한다.
    await assessment_repository.delete_assessment(record.assessment_id)


# assessment_id(=통합 session_id)로 검사 결과를 가져옴. 없으면 None.
async def get_assessment(assessment_id: str) -> Optional[AssessmentRecord]:
    session = await session_repository.find_session(assessment_id)
    if session is not None and session.assessment.assessment_id:
        # 검사와 PREF가 모두 소비됐으면 예전처럼 없는 것으로 취급한다.
        if (
            session.assessment.tests_consumed
            and session.assessment.preference_consumed
        ):
            return None
        return _session_to_record(session)

    # 예전 assessment:{id} 데이터와의 하위 호환
    return await assessment_repository.find_assessment(assessment_id)


# 요청에 온 식별자(session_id/assessment_id/applicant_id)로 통합 세션을 찾는다.
# 예전 assessment:{id} 데이터는 이 시점에 통합 세션으로 마이그레이션한다.
async def resolve_session(
    session_id: Optional[str] = None,
    assessment_id: Optional[str] = None,
    applicant_id: Optional[str] = None,
) -> Optional[InterviewSession]:
    if session_id:
        session = await session_repository.find_session(session_id)
        if session is not None:
            return session

    if assessment_id:
        session = await session_repository.find_session(assessment_id)
        if session is not None:
            return session

        legacy = await assessment_repository.find_assessment(assessment_id)
        if legacy is not None:
            session = InterviewSession(
                session_id=legacy.session_id or legacy.assessment_id,
                applicant_id=(
                    legacy.applicant_id
                    if legacy.applicant_id and legacy.applicant_id != "unknown"
                    else None
                ),
            )
            _apply_record_to_session(session, legacy)
            await session_repository.save_session(session)
            await assessment_repository.delete_assessment(assessment_id)
            return session

    if applicant_id:
        active_id = await session_repository.find_active_session_id(applicant_id)
        if active_id:
            session = await session_repository.find_session(active_id)
            if session is None:
                return None
            request_owner = normalize_applicant_id(applicant_id)
            session_owner = normalize_applicant_id(session.applicant_id)
            if session_owner and request_owner and session_owner != request_owner:
                return None
            return session

    return None


# 검사 결과 전체 삭제
async def clear_assessment(assessment_id: str) -> None:
    session = await session_repository.find_session(assessment_id)
    if session is not None:
        await session_repository.delete_session(assessment_id)
        if session.applicant_id:
            await session_repository.delete_active_session(
                session.applicant_id, assessment_id
            )
    await assessment_repository.delete_assessment(assessment_id)


# AI 성격 분석 결과와 면접 원문을 세션에 저장 (품종 추천에서 재사용)
async def save_personality_analysis(
    assessment_id: str,
    analysis: Dict[str, Any],
    interview_turns: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    profile: Optional[Dict[str, Any]] = None,
    applicant_id: Optional[str] = None,
) -> None:
    session = await session_repository.find_session(session_id or assessment_id)
    if session is None or not session.assessment.assessment_id:
        migrated = await _load_session_for_update(assessment_id)
        if migrated is not None:
            session = migrated
    if session is None and session_id:
        session = await session_repository.find_session(session_id)
    if session is None:
        return

    session.assessment.personality_analysis = analysis

    if profile is not None:
        session.assessment.profile = dict(profile)

    if applicant_id and applicant_id != "unknown":
        if not session.applicant_id or session.applicant_id == "unknown":
            session.applicant_id = applicant_id

    if interview_turns is not None:
        turns = [
            InterviewTurn(
                question=str(turn.get("question") or ""),
                answer=turn.get("answer"),
            )
            for turn in interview_turns
        ]
        # 더 완전한 기록이 오면 교체하고, 짧은 중복 기록이면 기존 history를 유지한다.
        if len(turns) >= len(session.history):
            session.history = turns

    await session_repository.save_session(session)


# 3개 검사 결과가 남아 있는지 (아직 최종 피드백에 안 쓰였는지)
def has_questionnaire_tests(record: AssessmentRecord) -> bool:
    return bool(record.neo or record.anger or record.pclr)


# PREF 결과가 남아 있는지 (아직 품종 추천에 안 쓰였는지)
def has_preference(record: AssessmentRecord) -> bool:
    return bool(record.preference)


# 두 갈래(3개 검사 / PREF)가 모두 소비됐는지
def _is_empty(record: AssessmentRecord) -> bool:
    return not has_questionnaire_tests(record) and not has_preference(record)


# 최종 피드백이 끝난 뒤 NEO/ANGER/PCLR을 소비
# 프로필/면접 기록은 품종 추천 LLM이 다시 볼 수 있도록 세션에 남겨 둔다.
async def clear_questionnaire_tests(assessment_id: str) -> None:
    session = await _load_session_for_update(assessment_id)
    if session is None:
        return

    assessment = session.assessment
    # 원응답은 소비하되, 품종 추천 LLM이 볼 수 있는 스냅샷은 남긴다.
    if assessment.neo or assessment.anger or assessment.pclr:
        assessment.test_responses = {
            "neo": list(assessment.neo),
            "anger": list(assessment.anger),
            "pclr": list(assessment.pclr),
        }

    assessment.neo = []
    assessment.anger = []
    assessment.pclr = []
    assessment.tests_consumed = True

    await session_repository.save_session(session)


# 품종 추천이 끝난 뒤 PREF를 소비
# 세션 자체는 면접 history/분석 결과를 위해 유지하고, 소비 플래그만 남긴다.
async def clear_preference(assessment_id: str) -> None:
    session = await _load_session_for_update(assessment_id)
    if session is None:
        return

    session.assessment.preference = {}
    session.assessment.preference_consumed = True
    await session_repository.save_session(session)
