from __future__ import annotations

from typing import Any, Dict, List, Optional

from server.schemas.interview import (
    ApplicantProfile,
    PersonalityTestResult,
)

# 지원자 프로필 JSON 객체로 변환
def profile_object(profile: Optional[ApplicantProfile]) -> Dict[str, Any]:
    if profile is None:
        return {
            "profile": {
                "status": "not_provided",
                "note": "지원자 기본정보가 없습니다. 질문을 생성하되, 추가 확인이 필요합니다.",
            }
        }

    data: Dict[str, Any] = {"status": "provided"}
    if profile.name:
        data["name"] = profile.name
    if profile.age is not None:
        data["age"] = profile.age
    if profile.housing:
        data["housing"] = {
            "housingType": profile.housing.housing_type or "미입력",
            "location": f"{profile.housing.location_city or '미입력'}, "
                        f"{profile.housing.location_region or '미입력'}",
        }
    if profile.lifestyle:
        l = profile.lifestyle
        data["lifestyle"] = {
            "job": l.job or "미입력",
            "workPattern": l.work_pattern or "미입력",
            "dailyAbsenceHours": f"{l.daily_absence_hours}시간"
            if l.daily_absence_hours is not None
            else "미입력",
            "householdMembers": l.household_members or "미입력",
            "existingPets": l.existing_pets
            if l.existing_pets is not None
            else "미입력",
            "allergies": l.allergies or "미입력",
        }
    data["detailApiUrl"] = (
        profile.profile_backend_api_url.format(applicant_id=profile.applicant_id)
    )
    return {"profile": data}


# PREF 검사 결과 JSON 객체로 변환
def preference_object(preference: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not preference:
        return {}

    from ai.preference.answer_labels import preference_answers_object

    return preference_answers_object(preference)


# 성격검사 결과 JSON 객체로 변환
def personality_object(personality: Optional[PersonalityTestResult]) -> Dict[str, Any]:
    if personality is None:
        return {
            "personality": {
                "status": "not_provided",
                "note": "성격검사 결과가 제공되지 않았습니다.",
            }
        }

    data: Dict[str, Any] = {"status": "provided"}

    if personality.summary:
        data["summary"] = personality.summary

    def _scale(name: str, values: Optional[List[int]], note: str) -> Optional[Dict[str, Any]]:
        if not values:
            return None
        return {"scores": values, "scale": note}

    neo = _scale("NEO", personality.neo, "1~5")
    anger = _scale("ANGER", personality.anger, "1~4")
    pclr = _scale("PCL-R", personality.pclr, "0~2")

    pref_obj = preference_object(personality.preference)
    if pref_obj:
        data["preference"] = pref_obj["preference"]

    tests: Dict[str, Any] = {}
    if neo:
        tests["neo"] = neo
    if anger:
        tests["anger"] = anger
    if pclr:
        tests["pclr"] = pclr
    if tests:
        data["tests"] = tests

    return {"personality": data}