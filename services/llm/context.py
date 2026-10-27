from __future__ import annotations

from typing import Any, Dict, List, Optional

from schemas.interview import (
    ApplicantProfile,
    PersonalityTestResult,
)
from services.assessment.questionnaire import (
    QUESTIONS,
    order_items,
    validate_answer_value,
)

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
    pclr = _scale("PCLR", personality.pclr, "0~2")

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


# 알고리즘이 채점한 설문 결과(3개 검사 + PREF)를 LLM 입력용 JSON 객체로 만든다.
# 검사 결과가 저장되지 않았으면 None.
def scored_assessment_object(
    neo: Optional[List[int]],
    anger: Optional[List[int]],
    pclr: Optional[List[int]],
    preference: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not (neo and anger and pclr):
        return None

    from services.assessment.scoring_rules import (
        comprehensive_verdict,
        simple_adoption_summary,
        to_json_data,
    )
    from services.recommendation.preference_matching import preference_fit_score

    final = comprehensive_verdict(neo_a=neo, anger_a=anger, pclr_a=pclr)
    data = to_json_data(final)
    summary = simple_adoption_summary(final)

    scores: Dict[str, Any] = {
        "neo": summary["neo"],
        "anger": summary["anger"],
        "pclr": summary["pclr"],
    }
    if preference:
        try:
            scores["pref"] = preference_fit_score(preference)
        except Exception:
            # 저장된 PREF가 검증 불가한 경우 점수만 생략한다.
            pass

    return {
        "scores": scores,
        "passed": summary["total"],
        "verdict": data["verdict"],
        "analysis": data["personalityAnalysis"],
    }


# 설문 원응답 dict({"neo": {...}, ...})를 문항 순서대로 정렬+검증해 점수 리스트로 변환
def _ordered_scores(answers: Dict[str, Any], test: str) -> Optional[List[int]]:
    raw = answers.get(test)
    if not isinstance(raw, dict) or not raw:
        return None

    scores: List[int] = []
    for key in order_items(test.upper()):
        if key not in raw:
            raise ValueError(f"{test.upper()} 검사의 누락된 문항: {key}")
        scores.append(validate_answer_value(int(raw[key]), test.upper()))
    return scores


# Redis에 저장된 설문 답안만으로 성격검사 입력 객체를 만든다.
# 검사 답안이 하나도 없으면 None.
def personality_from_answers(
    answers: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not answers:
        return None

    neo = _ordered_scores(answers, "neo")
    anger = _ordered_scores(answers, "anger")
    pclr = _ordered_scores(answers, "pclr")
    if not (neo or anger or pclr):
        return None

    return personality_object(
        PersonalityTestResult(neo=neo, anger=anger, pclr=pclr)
    )["personality"]