from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.assessment import AssessmentRecord
from models.session import InterviewSession, InterviewTurn
from repositories import assessment_repository

# assessment_id로 저장된 검사 결과를 찾지 못했거나, 필요한 부분이 이미 소비됐을 때
class AssessmentNotFoundError(ValueError):
    pass


# 저장된 검사 번들 -> 조회용 AssessmentRecord
def _session_to_record(session: InterviewSession) -> AssessmentRecord:
    assessment = session.assessment
    return AssessmentRecord(
        assessment_id=session.assessment_id,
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


# AssessmentRecord를 검사 번들의 assessment 파트에 반영한다.
# 면접 history는 건드리지 않는다.
def _apply_record_to_session(
    session: InterviewSession,
    record: AssessmentRecord,
) -> None:
    assessment = session.assessment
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

    # 기록에 면접 원문만 있고 세션 history가 비어 있으면 복원한다.
    if not session.history and record.interview_turns:
        session.history = [
            InterviewTurn(
                question=str(turn.get("question") or ""),
                answer=turn.get("answer"),
            )
            for turn in record.interview_turns
        ]


# 설문 제출 내용이 이미 저장돼 있는지 (면접/최종 결과 흐름에서 확인용)
def has_questionnaire_data(session: Optional[InterviewSession]) -> bool:
    if session is None:
        return False
    assessment = session.assessment
    return bool(
        assessment.raw_answers
        or assessment.neo
        or assessment.anger
        or assessment.pclr
        or assessment.preference
        or assessment.test_responses
    )


# 검사 결과를 assessment_id 키에 저장 (TTL 포함)
async def save_assessment(
    record: AssessmentRecord,
    ttl_seconds: int = assessment_repository.ASSESSMENT_TTL_SECONDS,
) -> None:
    session = await assessment_repository.find(record.assessment_id)
    if session is None:
        session = InterviewSession(assessment_id=record.assessment_id)

    _apply_record_to_session(session, record)
    await assessment_repository.save(session, ttl_seconds)


# assessment_id로 검사 결과를 가져옴. 없거나 전부 소비됐으면 None.
async def get_assessment(assessment_id: str) -> Optional[AssessmentRecord]:
    session = await assessment_repository.find(assessment_id)
    if session is None:
        return None

    # 검사와 PREF가 모두 소비됐으면 없는 것으로 취급한다.
    if session.assessment.tests_consumed and session.assessment.preference_consumed:
        return None
    return _session_to_record(session)


# assessment_id로 검사 번들을 찾는다. 없으면 None.
async def resolve_session(
    assessment_id: Optional[str] = None,
) -> Optional[InterviewSession]:
    if not assessment_id:
        return None
    return await assessment_repository.find(assessment_id)


# AI 성격 분석 결과와 면접 원문을 검사 번들에 저장 (품종 추천에서 재사용)
async def save_personality_analysis(
    assessment_id: str,
    analysis: Dict[str, Any],
    interview_turns: Optional[List[Dict[str, Any]]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> None:
    session = await assessment_repository.find(assessment_id)
    if session is None:
        return

    session.assessment.personality_analysis = analysis

    if profile is not None:
        session.assessment.profile = dict(profile)

    if interview_turns is not None:
        turns = [
            InterviewTurn(
                question=str(turn.get("question") or ""),
                answer=turn.get("answer"),
                flag=turn.get("flag"),
            )
            for turn in interview_turns
        ]
        # 더 완전한 기록이 오면 교체하고, 짧은 중복 기록이면 기존 history를 유지한다.
        if len(turns) >= len(session.history):
            session.history = turns

    await assessment_repository.save(session)


# 3개 검사 결과가 남아 있는지 (아직 최종 피드백에 안 쓰였는지)
def has_questionnaire_tests(record: AssessmentRecord) -> bool:
    return bool(record.neo or record.anger or record.pclr)


# 최종 피드백이 끝난 뒤 NEO/ANGER/PCLR을 소비
# 프로필/면접 기록은 품종 추천 LLM이 다시 볼 수 있도록 남겨 둔다.
async def clear_questionnaire_tests(assessment_id: str) -> None:
    session = await assessment_repository.find(assessment_id)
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

    await assessment_repository.save(session)


# 품종 추천이 끝난 뒤 PREF를 소비
# 번들 자체는 면접 history/분석 결과를 위해 유지하고, 소비 플래그만 남긴다.
async def clear_preference(assessment_id: str) -> None:
    session = await assessment_repository.find(assessment_id)
    if session is None:
        return

    session.assessment.preference = {}
    session.assessment.preference_consumed = True
    await assessment_repository.save(session)
