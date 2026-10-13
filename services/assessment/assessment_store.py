from __future__ import annotations

from typing import Optional

from models.assessment import AssessmentRecord
from repositories import assessment_repository

# assessment_id로 저장된 검사 결과를 찾지 못했거나, 필요한 부분이 이미 소비됐을 때
class AssessmentNotFoundError(ValueError):
    pass


# 검사 결과를 저장 (TTL 포함)
async def save_assessment(
    record: AssessmentRecord,
    ttl_seconds: int = assessment_repository.ASSESSMENT_TTL_SECONDS,
) -> None:
    await assessment_repository.save_assessment(record, ttl_seconds)


# assessment_id로 검사 결과를 가져옴. 없으면 None.
async def get_assessment(assessment_id: str) -> Optional[AssessmentRecord]:
    return await assessment_repository.find_assessment(assessment_id)


# 검사 결과 전체 삭제
async def clear_assessment(assessment_id: str) -> None:
    await assessment_repository.delete_assessment(assessment_id)


# 3개 검사 결과가 남아 있는지 (아직 최종 피드백에 안 쓰였는지)
def has_questionnaire_tests(record: AssessmentRecord) -> bool:
    return bool(record.neo or record.anger or record.pclr)


# PREF 결과가 남아 있는지 (아직 품종 추천에 안 쓰였는지)
def has_preference(record: AssessmentRecord) -> bool:
    return bool(record.preference)


# 두 갈래(3개 검사 / PREF)가 모두 소비됐는지
def _is_empty(record: AssessmentRecord) -> bool:
    return not has_questionnaire_tests(record) and not has_preference(record)


# 최종 피드백이 끝난 뒤 NEO/ANGER/PCLR(+profile)을 소비
# PREF까지 이미 소비됐다면 키 자체를 삭제
async def clear_questionnaire_tests(assessment_id: str) -> None:
    record = await assessment_repository.find_assessment(assessment_id)
    if record is None:
        return

    record.neo = []
    record.anger = []
    record.pclr = []
    record.profile = None

    if _is_empty(record):
        await assessment_repository.delete_assessment(assessment_id)
    else:
        await assessment_repository.save_assessment(record)


# 품종 추천이 끝난 뒤 PREF를 소비
# 3개 검사까지 이미 소비됐다면 키 자체를 삭제
async def clear_preference(assessment_id: str) -> None:
    record = await assessment_repository.find_assessment(assessment_id)
    if record is None:
        return

    record.preference = {}

    if _is_empty(record):
        await assessment_repository.delete_assessment(assessment_id)
    else:
        await assessment_repository.save_assessment(record)
