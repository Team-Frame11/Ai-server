from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from models.assessment import AssessmentRecord
from models.session import InterviewTurn
from schemas.breed import (
    BreedPreferenceRecommendationRequest,
    BreedPreferenceRecommendationResponse,
)
from schemas.interview import ApplicantProfile
from services.assessment.assessment_store import (
    AssessmentNotFoundError,
    clear_preference,
    get_assessment,
    resolve_session,
)
from services.assessment.personality_analysis import TEST_META
from services.interview.session import check_session_owner, normalize_applicant_id
from services.session_errors import SessionOwnerMismatchError
from services.llm.client import create_llm
from services.llm.context import profile_object
from services.llm.json_utils import extract_json, json_text
from services.recommendation.answer_labels import preference_answers_object
from services.recommendation.preference_matching import (
    PreferenceValidationError,
    score_breeds,
)

logger = logging.getLogger(__name__)

# 견종 추천은 출력이 짧아서 성격 분석보다 작은 토큰 예산으로 충분하다.
LLM = create_llm(700)

# 견종 후보 수: PREF 알고리즘이 hard constraint를 통과시킨 상위 후보만 LLM에 넘긴다.
CANDIDATE_LIMIT = 10

_SYSTEM_PROMPT = json_text({
    "role": "반려동물 입양 매칭 및 입양 대상 추천 전문가",
    "objective": (
        "지원자의 PREF 선호도, NEO/ANGER/PCLR 성격검사 응답, AI 최종 피드백, "
        "AI 면접 질문/답변 원문, 회원 프로필을 모두 직접 검토한 뒤, PREF 알고리즘 "
        "후보 중 가장 적합한 견종 1종과 입양 대상의 성별/나이 범위/몸무게 범위를 결정한다."
    ),
    "inputSections": {
        "applicantProfile": (
            "주거 공간, 하루 부재 시간, 동거인/아이/현재 반려동물/알레르기/양육 경험. "
            "없으면 status=not_provided로 표시된다."
        ),
        "preferenceAnswers": "PREF 6문항의 답변과 한국어 라벨.",
        "personalityTestAnswers": (
            "NEO/ANGER/PCLR 문항별 원점수, 척도, 0~100 환산 percent, 수준(level). "
            "최종 피드백 전이면 이 원점수가 성격 판단의 핵심 자료다."
        ),
        "aiFinalFeedback": (
            "최종 피드백에서 생성된 traits, overallSummary, profileVector. "
            "없으면 null이며, 이때는 personalityTestAnswers를 직접 해석한다."
        ),
        "interviewHistory": (
            "AI 면접 질문과 지원자 답변 원문. 지원자가 실제로 말한 산책/돌봄 계획, "
            "부재 시간, 가족 환경, 입양 동기와 우려사항을 확인한다. 없으면 빈 배열이다."
        ),
        "prefAlgorithmCandidates": (
            "PREF 공간/크기 hard constraint를 통과한 견종 후보와 matchScore, "
            "energy/barking/affection/shedding 특성, size, weightKg."
        ),
        "allowedBreeds": "recommendation으로 고를 수 있는 nameKo 목록.",
        "dataAvailability": "각 자료가 실제로 제공됐는지 여부.",
    },
    "decisionProcedure": [
        "1. dataAvailability를 확인하고 실제로 제공된 자료만 사용한다. 없는 자료를 추측하지 않는다.",
        "2. preferenceAnswers와 prefAlgorithmCandidates의 matchScore를 비교해 현실적인 후보 범위를 잡는다.",
        "3. NEO의 책임감/계획성/정서적 안정성/공감/적응력, ANGER의 감정·자제·충동·스트레스·좌절 조절, "
        "PCLR의 공감/책임감/자제력/약속 이행/생명 존중 수준을 확인한다.",
        "4. aiFinalFeedback이 있으면 overallSummary와 profileVector(활동량 수용력/소음 감수성/"
        "애정 교감 욕구/관리 감당력)를 우선 반영한다.",
        "5. interviewHistory에서 산책·돌봄 시간, 부재 시간, 주거/가족 환경, 입양 동기와 우려사항을 "
        "구체적 발언 기준으로 확인한다. 답변에 없는 내용은 만들지 않는다.",
        "6. applicantProfile의 주거 공간/부재 시간/동거인/아이/현재 반려동물/알레르기/경험을 확인한다.",
        "7. 위 근거를 견종 특성(energy, barking, affection, shedding, space, size, weightKg)에 매핑해 "
        "allowedBreeds 중 가장 적합한 1종을 고른다.",
        "8. 고른 견종과 지원자 상황에 맞는 성별/나이 범위/몸무게 범위를 현실적으로 정한다.",
    ],
    "matchingGuidance": {
        "activity": (
            "활동량 수용력이 높고 산책 계획이 구체적이면 energy가 높은 견종을, "
            "부재 시간이 길거나 활동량이 낮으면 energy가 낮은 견종을 우선한다."
        ),
        "noise": "소음 감수성이 낮으면 barking이 높은 견종을 피한다.",
        "affection": (
            "애정 교감 욕구가 높으면 affection=skinship, 독립적이면 "
            "moderate/independent를 고려한다."
        ),
        "care": "관리 감당력이 낮거나 알레르기가 있으면 shedding이 낮은 견종을 우선한다.",
        "space": (
            "좁은 주거 공간이거나 부재 시간이 길면 space 요구가 낮고 독립적인 견종을 우선한다."
        ),
        "consistency": (
            "PREF matchScore가 높은 후보를 기본으로 하되, 성격·면접·프로필 근거가 강하면 "
            "차순위 후보를 선택할 수 있다. 단, allowedBreeds 밖으로 나가거나 hard constraint를 "
            "위반해서는 안 된다."
        ),
    },
    "rules": [
        "recommendation은 반드시 allowedBreeds의 nameKo 중 하나를 그대로 쓴다. "
        "목록 밖 견종, 영문 label, 새 이름을 만들지 않는다.",
        "자료에 없는 내용을 지어내지 않는다. 특히 면접에서 하지 않은 발언이나 프로필에 없는 조건을 추측하지 않는다.",
        "PREF hard constraint(공간/크기)를 위반하는 견종은 고르지 않는다.",
        "gender는 male, female, neutering 중 하나만 쓴다. 성별에 대한 근거가 없으면 neutering을 기본값으로 쓴다.",
        "min_age/max_age는 입양 대상 개의 나이(연)이며 정수다. 0 이상 25 이하, min_age <= max_age를 지킨다.",
        "min_weight/max_weight는 kg 단위 실수다. 0보다 크고 100 이하, min_weight <= max_weight를 지킨다. "
        "견종의 weightKg를 기준으로 현실적인 범위를 만든다.",
        "설명, 이유, 마크다운, 코드펜스 없이 outputFormat의 JSON 객체만 출력한다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {
            "recommendation": "토이푸들",
            "gender": "neutering",
            "min_age": 1,
            "max_age": 6,
            "min_weight": 2.0,
            "max_weight": 4.0,
        },
        "keys": {
            "recommendation": "allowedBreeds 중 하나인 견종 한국어명",
            "gender": "male | female | neutering",
            "min_age": "최소 나이(정수, 연)",
            "max_age": "최대 나이(정수, 연)",
            "min_weight": "최소 몸무게(실수, kg)",
            "max_weight": "최대 몸무게(실수, kg)",
        },
    },
})


# 검사 원점수를 LLM이 해석할 수 있는 문항별 객체로 변환
def _test_context(record: AssessmentRecord) -> Dict[str, Any]:
    tests: Dict[str, Any] = {}
    # 최종 피드백이 끝났으면 원응답 대신 남겨 둔 스냅샷을 사용한다.
    for category, answers in (
        ("neo", record.neo or record.test_responses.get("neo", [])),
        ("anger", record.anger or record.test_responses.get("anger", [])),
        ("pclr", record.pclr or record.test_responses.get("pclr", [])),
    ):
        if not answers:
            continue

        items: List[Dict[str, Any]] = []
        for key, raw in zip(TEST_META[category].keys(), answers):
            meta = TEST_META[category][key]
            lo, hi = meta["min"], meta["max"]
            percent = round((float(raw) - lo) / (hi - lo) * 100, 1)
            if percent < 40:
                level = "낮음"
            elif percent >= 60:
                level = "높음"
            else:
                level = "보통"
            items.append({
                "key": key,
                "label": meta["label"],
                "rawScore": raw,
                "scale": f"{lo}~{hi}",
                "percent": percent,
                "level": level,
            })
        tests[category] = items
    return tests


def _candidate_payload(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "breed": candidate["breed"],
            "nameKo": candidate["nameKo"],
            "matchScore": candidate["matchScore"],
            "size": candidate["size"],
            "weightKg": candidate.get("weightKg"),
            "traits": candidate["traits"],
        }
        for candidate in candidates
    ]


def _resolve_profile(
    record: AssessmentRecord,
    override: Optional[ApplicantProfile],
    session=None,
) -> Optional[ApplicantProfile]:
    if override is not None:
        return override
    if session is not None and session.assessment.profile is not None:
        return ApplicantProfile(**session.assessment.profile)
    if record.profile is not None:
        return ApplicantProfile(**record.profile)
    return None


def _turn_payload(turns: List[InterviewTurn]) -> List[Dict[str, Any]]:
    return [
        {
            "turn": index,
            "question": str(turn.question or ""),
            "answer": str(turn.answer or "답변 없음"),
        }
        for index, turn in enumerate(turns, start=1)
    ]


async def _load_interview_turns(
    record: AssessmentRecord,
    payload: BreedPreferenceRecommendationRequest,
    session=None,
) -> List[Dict[str, Any]]:
    # 통합 세션에 저장된 면접 기록을 최우선으로 쓴다.
    if session is not None and session.history:
        return _turn_payload(session.history)

    # 세션이 없거나 아직 면접 기록이 비어 있으면 요청의 previous_turns를 쓴다.
    if payload.previous_turns:
        return _turn_payload(payload.previous_turns)

    # 최종 피드백이 먼저 호출됐다면 그때 저장해 둔 면접 원문을 쓴다.
    if record.interview_turns:
        return [
            {
                "turn": index,
                "question": str(turn.get("question") or ""),
                "answer": str(turn.get("answer") or "답변 없음"),
            }
            for index, turn in enumerate(record.interview_turns, start=1)
        ]
    return []


def _build_input(
    record: AssessmentRecord,
    candidates: List[Dict[str, Any]],
    interview_turns: List[Dict[str, Any]],
    profile: Optional[ApplicantProfile],
) -> Dict[str, Any]:
    test_context = _test_context(record)

    return {
        "assessmentId": record.assessment_id,
        "applicantId": record.applicant_id,
        "applicantProfile": profile_object(profile)["profile"],
        "preferenceAnswers": preference_answers_object(record.preference)["preference"]["answers"],
        "personalityTestAnswers": test_context,
        "aiFinalFeedback": record.personality_analysis,
        "interviewHistory": interview_turns,
        "prefAlgorithmCandidates": _candidate_payload(candidates),
        "allowedBreeds": [candidate["nameKo"] for candidate in candidates],
        "dataAvailability": {
            "profile": profile is not None,
            "preference": True,
            "personalityTests": bool(test_context),
            "aiFinalFeedback": bool(record.personality_analysis),
            "interviewHistory": bool(interview_turns),
        },
        "note": (
            "prefAlgorithmCandidates는 PREF 공간/크기 hard constraint를 통과한 후보만 포함한다. "
            "allowedBreeds 중에서 성격·면접·프로필 근거를 종합해 하나를 고른다."
        ),
    }


def _normalize_text(value: Any) -> str:
    return "".join(str(value or "").lower().split()).replace("_", "").replace("-", "")


def _select_candidate(
    raw_recommendation: Any,
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    requested = _normalize_text(raw_recommendation)
    if not requested:
        return candidates[0]

    for candidate in candidates:
        if (
            _normalize_text(candidate["nameKo"]) == requested
            or _normalize_text(candidate["breed"]) == requested
        ):
            return candidate
    return candidates[0]


def _to_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_gender(value: Any) -> str:
    mapping = {
        "male": "male",
        "m": "male",
        "수컷": "male",
        "남아": "male",
        "female": "female",
        "f": "female",
        "암컷": "female",
        "여아": "female",
        "neutering": "neutering",
        "neutered": "neutering",
        "중성화": "neutering",
        "중성": "neutering",
        "neutral": "neutering",
    }
    return mapping.get(str(value or "").strip().lower(), "neutering")


def _fallback_age_range(breed: Dict[str, Any]) -> Tuple[int, int]:
    return {
        "small": (1, 8),
        "medium": (1, 7),
        "large": (1, 6),
    }.get(str(breed.get("size") or "medium"), (1, 7))


def _fallback_weight_range(breed: Dict[str, Any]) -> Tuple[float, float]:
    weight = _to_float(breed.get("weightKg"))
    if weight is None or weight <= 0:
        weight = {
            "small": 5.0,
            "medium": 15.0,
            "large": 30.0,
        }.get(str(breed.get("size") or "medium"), 10.0)

    low = max(0.1, round(weight * 0.8, 1))
    high = max(low, round(weight * 1.2, 1))
    if high == low:
        high = round(low + 1.0, 1)
    return low, high


def _age_range(data: Dict[str, Any], breed: Dict[str, Any]) -> Tuple[int, int]:
    fallback = _fallback_age_range(breed)
    low = _to_int(data.get("min_age"))
    high = _to_int(data.get("max_age"))
    if low is None or high is None or low < 0 or high > 25 or low > high:
        return fallback

    if low == high:
        if high < 25:
            high += 1
        elif low > 0:
            low -= 1
    return low, high


def _weight_range(data: Dict[str, Any], breed: Dict[str, Any]) -> Tuple[float, float]:
    fallback = _fallback_weight_range(breed)
    low = _to_float(data.get("min_weight"))
    high = _to_float(data.get("max_weight"))
    if low is None or high is None or low <= 0 or high > 100 or low > high:
        return fallback

    low = round(low, 1)
    high = round(high, 1)
    if low == high:
        if high < 100:
            high = round(high + 0.5, 1)
        elif low > 0.5:
            low = round(low - 0.5, 1)
    return low, high


def _to_response(
    data: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> BreedPreferenceRecommendationResponse:
    breed = _select_candidate(data.get("recommendation"), candidates)
    min_age, max_age = _age_range(data, breed)
    min_weight, max_weight = _weight_range(data, breed)

    return BreedPreferenceRecommendationResponse(
        recommendation=breed["nameKo"],
        gender=_normalize_gender(data.get("gender")),
        min_age=min_age,
        max_age=max_age,
        min_weight=min_weight,
        max_weight=max_weight,
    )


def _fallback_response(
    candidates: List[Dict[str, Any]],
) -> BreedPreferenceRecommendationResponse:
    breed = candidates[0]
    min_age, max_age = _fallback_age_range(breed)
    min_weight, max_weight = _fallback_weight_range(breed)
    return BreedPreferenceRecommendationResponse(
        recommendation=breed["nameKo"],
        gender="neutering",
        min_age=min_age,
        max_age=max_age,
        min_weight=min_weight,
        max_weight=max_weight,
    )


async def _recommend_with_llm(
    record: AssessmentRecord,
    candidates: List[Dict[str, Any]],
    interview_turns: List[Dict[str, Any]],
    profile: Optional[ApplicantProfile],
) -> BreedPreferenceRecommendationResponse:
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=json_text(
            _build_input(record, candidates, interview_turns, profile)
        )),
    ]
    response = await LLM.ainvoke(messages)
    data = extract_json(response.content)
    return _to_response(data, candidates)


async def recommend_breed_by_assessment(
    payload: BreedPreferenceRecommendationRequest,
) -> BreedPreferenceRecommendationResponse:
    # session_id를 우선 사용하고, 예전 assessment_id/applicant_id도 지원한다.
    session = await resolve_session(
        session_id=payload.session_id,
        assessment_id=payload.assessment_id,
        applicant_id=payload.applicant_id,
    )
    if session is not None:
        check_session_owner(session, payload.applicant_id)

    assessment_id = (
        session.assessment.assessment_id
        if session is not None and session.assessment.assessment_id
        else payload.assessment_id
    )
    record = await get_assessment(assessment_id) if assessment_id else None
    if record is None or not record.preference:
        raise AssessmentNotFoundError(
            "session_id/assessment_id에 해당하는 PREF 검사 결과가 없거나 이미 소비되었습니다: "
            f"{assessment_id or payload.session_id or payload.applicant_id}"
        )

    request_owner = normalize_applicant_id(payload.applicant_id)
    record_owner = normalize_applicant_id(record.applicant_id)
    if request_owner and record_owner and record_owner != request_owner:
        raise SessionOwnerMismatchError(
            f"검사 결과의 applicant_id={record_owner}와 요청 applicant_id={request_owner}가 다릅니다."
        )

    # 최종 피드백이 먼저 끝났다면 저장된 AI 성격 분석을 쓴다.
    # 아직이면 NEO/ANGER/PCLR 원점수와 프로필을 직접 LLM에 넘긴다.
    has_personality = bool(record.personality_analysis) or bool(
        record.neo and record.anger and record.pclr
    )
    if not has_personality:
        raise AssessmentNotFoundError(
            "session_id/assessment_id에 해당하는 NEO/ANGER/PCLR 검사 또는 AI 성격 분석 결과가 "
            f"없거나 이미 소비되었습니다: {assessment_id or payload.session_id or payload.applicant_id}"
        )

    candidates = score_breeds(record.preference, top_n=CANDIDATE_LIMIT)
    if not candidates:
        raise PreferenceValidationError(
            "선호 조건(공간/크기)에 맞는 견종 후보가 없습니다.",
            field="livingSpace",
        )

    profile = _resolve_profile(record, payload.profile, session)
    interview_turns = await _load_interview_turns(record, payload, session)

    try:
        recommended = await _recommend_with_llm(
            record,
            candidates,
            interview_turns,
            profile,
        )
    except Exception as e:
        logger.warning(
            "[breed_recommendation] LLM 추천 실패, PREF 1순위 fallback 사용: %s: %s",
            type(e).__name__,
            e,
        )
        recommended = _fallback_response(candidates)

    # 품종 추천은 한 번만 쓸 수 있도록 PREF를 소비한다.
    # NEO/ANGER/PCLR은 최종 피드백에서도 써야 하므로 건드리지 않는다.
    await clear_preference(record.assessment_id)

    return recommended
