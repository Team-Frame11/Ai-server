from __future__ import annotations

from typing import Any, Dict, List, Optional

from schemas.interview import (
    ApplicantProfile,
    PersonalityTestResult,
)
from services.assessment.questionnaire import QUESTIONS

# 회원 상세정보 조회용 API URL 템플릿
PROFILE_DETAIL_API_URL = "https://api.internal.example.com/v1/profiles/{id}"


# 유무 -> "있음/없음/미입력" 문구 변환
def _yes_no(value: Optional[bool]) -> str:
    if value is None:
        return "미입력"
    return "있음" if value else "없음"


# 지원자 프로필 JSON 객체로 변환
def profile_object(profile: Optional[ApplicantProfile]) -> Dict[str, Any]:
    if profile is None:
        return {
            "profile": {
                "status": "not_provided",
                "note": "지원자 기본정보가 없습니다. 질문을 생성하되, 추가 확인이 필요합니다.",
            }
        }

    data: Dict[str, Any] = {
        "status": "provided",
        "id": profile.id,
        "livingSpace": profile.living_space or "미입력",
        "address": profile.address or "미입력",
        "workplace": profile.workplace or "미입력",
        "absenceHours": f"{profile.absence}시간" if profile.absence is not None else "미입력",
        "hasHousemate": _yes_no(profile.has_housemate),
        "hasPet": _yes_no(profile.has_pet),
        "petCount": profile.pet_count if profile.pet_count is not None else "미입력",
        "hasAllergy": _yes_no(profile.has_allergy),
        "hasChild": _yes_no(profile.has_child),
        "hasExperience": _yes_no(profile.has_experience),
        "detailApiUrl": PROFILE_DETAIL_API_URL.format(id=profile.id),
    }
    return {"profile": data}


# PREF 검사 결과 JSON 객체로 변환
def preference_object(preference: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not preference:
        return {}

    from services.recommendation.answer_labels import preference_answers_object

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
        keys = list(QUESTIONS.get(name, {}).keys())
        return {"keys": keys, "scores": values, "scale": note}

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