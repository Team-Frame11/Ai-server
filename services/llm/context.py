from __future__ import annotations

from typing import Any, Dict, List, Optional

from schemas.interview import (
    ApplicantProfile,
    PersonalityTestResult,
)
from services.assessment.questionnaire import (
    PREF_CHOICES,
    QUESTIONS,
    order_items,
    validate_answer_value,
)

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

    # 점수/판정만 보낸다. 검사별 서술형 analysis는 원점수와 중복이고 길어서 제외한다.
    return {
        "scores": scores,
        "passed": summary["total"],
        "verdict": data["verdict"],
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
# ---------------------------------------------------------------
# 설문 답변 숫자 -> 문장 변환 (AI 면접 질문 근거)
# ---------------------------------------------------------------
# 설문은 숫자(1~5, 0~2, 선택지 번호)로 저장된다. 숫자만으로는 면접 LLM이
# 무슨 뜻인지 알 수 없으므로, 문항 원문과 답변의 정도를 함께 문장으로 준다.
AGREEMENT_TEXT: Dict[str, Dict[int, str]] = {
    "NEO": {1: "전혀 아니다", 2: "대체로 아니다", 3: "보통이다", 4: "대체로 그렇다", 5: "매우 그렇다"},
    "ANGER": {1: "전혀 아니다", 2: "대체로 아니다", 3: "대체로 그렇다", 4: "매우 그렇다"},
    "PCLR": {0: "아니다", 1: "보통이다", 2: "그렇다"},
}

SCALE_MAX: Dict[str, int] = {"NEO": 5, "ANGER": 4, "PCLR": 2, "PREF": 5}

# PREF 리커트 3문항은 동의 정도가 아니라 선호의 세기라서 라벨을 따로 쓴다.
PREF_LIKERT_TEXT: Dict[str, Dict[int, str]] = {
    "sheddingTolerance": {
        1: "털 빠짐은 거의 감수하기 어려움",
        2: "털 빠짐을 조금만 감수",
        3: "털 빠짐은 보통 수준으로 감수",
        4: "털 빠짐을 대체로 감수",
        5: "털 빠짐을 충분히 감수",
    },
    "activityPreference": {
        1: "활동량이 적은 편 선호",
        2: "활동량이 조금 적은 편 선호",
        3: "활동량 보통 선호",
        4: "활동량이 많은 편 선호",
        5: "활동량이 매우 많은 편 선호",
    },
    "noiseSensitivity": {
        1: "소리·울음에 거의 둔감",
        2: "소리·울음에 별로 민감하지 않음",
        3: "소리·울음에 보통으로 민감",
        4: "소리·울음에 민감한 편",
        5: "소리·울음에 매우 민감",
    },
}


# PREF 답변 1개를 문장으로 바꾼다. 선택 문항이 번호로 와도 라벨로 변환한다.
def _pref_answer_text(key: str, value: Any) -> Optional[str]:
    if key in PREF_LIKERT_TEXT:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        text = PREF_LIKERT_TEXT[key].get(value)
        return f"{text} ({value}/{SCALE_MAX['PREF']})" if text else None

    from services.recommendation.answer_labels import PREF_LABELS

    choices = PREF_CHOICES.get(key, [])
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(choices):
        value = choices[value - 1]
    label = PREF_LABELS.get(key, {}).get(str(value), str(value))
    return label or None


# 프로필(회원정보)을 "항목: 값" 형태의 사실 목록으로 만든다.
def _profile_facts(profile: Optional[ApplicantProfile]) -> List[Dict[str, str]]:
    if profile is None:
        return []

    facts: List[Dict[str, str]] = []

    def _add(item: str, value: Any) -> None:
        if value is None or value == "":
            return
        facts.append({"item": item, "answer": str(value)})

    _add("주거 형태", profile.living_space)
    _add("주소", profile.address)
    _add("직장", profile.workplace)
    if profile.absence is not None:
        _add("하루 평균 부재 시간", f"{profile.absence}시간")
    _add("동거인", _yes_no(profile.has_housemate))
    _add("반려동물", _yes_no(profile.has_pet))
    _add("반려동물 수", profile.pet_count)
    _add("알레르기", _yes_no(profile.has_allergy))
    _add("자녀", _yes_no(profile.has_child))
    _add("양육 경험", _yes_no(profile.has_experience))
    # "미입력"은 사실이 아니므로 목록에서 뺀다.
    return [fact for fact in facts if fact["answer"] != "미입력"]


LONG_ABSENCE_HOURS = 8


def profile_must_check(profile: Optional[ApplicantProfile]) -> List[str]:
    if profile is None:
        return []

    checks: List[str] = []
    if profile.absence is not None and profile.absence >= LONG_ABSENCE_HOURS:
        checks.append(f"하루 부재 {profile.absence:g}시간: 집을 비우는 동안의 대체 돌봄 수단")
    if profile.has_allergy:
        checks.append("알레르기 있음: 증상 정도와 대처 방법")
    if profile.has_child:
        checks.append("자녀 있음: 아이와 반려동물의 안전 관리 방법")
    if profile.has_pet:
        checks.append("기존 반려동물 있음: 합사 계획과 적응 방법")
    if profile.has_experience is False:
        checks.append("반려 경험 없음: 입양 전에 준비한 내용")
    return checks


# 설문 답변(프로필 + NEO/ANGER/PCLR/PREF)을 면접 LLM이 읽을 수 있는 문장으로 바꾼다.
# 답변이 하나도 없으면 빈 객체를 돌려주고 프롬프트에 넣지 않는다.
def survey_object(
    answers: Optional[Dict[str, Any]],
    preference: Optional[Dict[str, Any]] = None,
    profile: Optional[ApplicantProfile] = None,
) -> Dict[str, Any]:
    answers = answers or {}
    facts: List[Dict[str, str]] = []

    for test, source_key in (("NEO", "neo"), ("ANGER", "anger"), ("PCLR", "pclr")):
        raw = answers.get(source_key)
        if not isinstance(raw, dict):
            continue
        for item_key in order_items(test):
            value = raw.get(item_key)
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            text = AGREEMENT_TEXT[test].get(value)
            if text is None:
                continue
            facts.append({
                "test": test,
                "item": QUESTIONS[test].get(item_key, item_key),
                "answer": f"{text} ({value}/{SCALE_MAX[test]})",
            })

    # 검증된 PREF 답변이 우선이고, 없으면 원응답(번호)을 쓴다.
    pref: Dict[str, Any] = dict(preference or {})
    raw_pref = answers.get("pref")
    if isinstance(raw_pref, dict):
        for key, value in raw_pref.items():
            pref.setdefault(key, value)
    for item_key in order_items("PREF"):
        if item_key not in pref:
            continue
        text = _pref_answer_text(item_key, pref[item_key])
        if not text:
            continue
        facts.append({
            "test": "PREF",
            "item": QUESTIONS["PREF"].get(item_key, item_key),
            "answer": text,
        })

    profile_facts = _profile_facts(profile)
    if not facts and not profile_facts:
        return {}

    return {
        "survey": {
            "note": (
                "설문 답변을 문장으로 바꾼 사실이다. 점수를 인용하지 말고 이 내용을 "
                "근거로 질문하며, 면접 답변이 어긋나면 확인해 사실을 바로잡는다."
            ),
            "profile": profile_facts,
            "answers": facts,
        }
    }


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