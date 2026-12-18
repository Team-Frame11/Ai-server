from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from models.assessment import AssessmentRecord
from models.session import InterviewTurn
from schemas.breed import BreedPreferenceRecommendationResponse
from schemas.interview import ApplicantProfile
from services.assessment.assessment_store import (
    AssessmentNotFoundError,
    clear_preference,
    get_assessment,
    resolve_session,
)
from services.assessment.personality_analysis import TEST_META
from services.llm.client import ainvoke_structured, create_llm, json_schema
from services.llm.context import profile_object
from services.llm.json_utils import extract_json, json_text, response_text
from services.llm.usage import log_usage
from services.recommendation.answer_labels import preference_answers_object
from services.recommendation.breed_catalog import (
    dog_breed_names,
    fetch_rescue_breeds,
    load_rescue_breeds_from_redis,
    map_to_backend_breed,
)
from services.recommendation.preference_matching import BREEDS, score_breeds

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
        "후보 중 가장 적합한 견종 1종과 추천 성별을 결정한다."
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
        "allowedBreeds": (
            "recommendation으로 고를 수 있는 nameKo 목록. 품종 DB에서 조회해 Redis에 "
            "보관 중인 실제 품종 이름이며, 반환값도 이 목록 안의 이름이어야 한다."
        ),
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
        "8. 고른 견종과 지원자 상황에 맞는 성별을 정한다. 근거가 없으면 neutering을 쓴다.",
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
        "설명, 이유, 마크다운, 코드펜스 없이 outputFormat의 JSON 객체만 출력한다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {
            "recommendation": "토이푸들",
            "gender": "neutering",
        },
        "keys": {
            "recommendation": "allowedBreeds 중 하나인 견종 한국어명",
            "gender": "male | female | neutering",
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
    session=None,
) -> Optional[ApplicantProfile]:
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
    session=None,
) -> List[Dict[str, Any]]:
    # 통합 세션에 저장된 면접 기록을 최우선으로 쓴다.
    if session is not None and session.history:
        return _turn_payload(session.history)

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
            "prefAlgorithmCandidates는 PREF 공간/크기 hard constraint를 통과해 품종 DB 이름으로 "
            "맞춘 후보만 포함한다. allowedBreeds(품종 DB 목록) 중에서 성격·면접·프로필 근거를 "
            "종합해 하나를 고른다."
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


# 특성표 이름 -> 품종 DB 이름 (정확히 같거나 포함 관계면 같은 품종으로 본다)
def _match_db_name(name: str, db_names: List[str]) -> Optional[str]:
    requested = _normalize_text(name)
    if not requested:
        return None
    for db_name in db_names:
        if _normalize_text(db_name) == requested:
            return db_name
    for db_name in db_names:
        normalized = _normalize_text(db_name)
        if normalized and (normalized in requested or requested in normalized):
            return db_name
    return None


# PREF 후보를 품종 DB(Redis)에 실제로 있는 이름으로 맞춘다.
# DB 목록이 비었거나 하나도 매칭되지 않으면 원래 후보를 그대로 쓴다.
def _align_candidates_to_db(
    candidates: List[Dict[str, Any]],
    db_names: List[str],
) -> Optional[List[Dict[str, Any]]]:
    aligned: List[Dict[str, Any]] = []
    seen = set()
    for candidate in candidates:
        db_name = _match_db_name(candidate["nameKo"], db_names)
        if db_name is None or db_name in seen:
            continue
        seen.add(db_name)
        aligned.append({**candidate, "nameKo": db_name})
    return aligned or None


def _db_candidates(
    preference: Dict[str, Any],
    db_names: List[str],
    ignore_constraints: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    scored = score_breeds(
        preference, top_n=len(BREEDS), ignore_constraints=ignore_constraints
    )
    aligned = _align_candidates_to_db(scored, db_names)
    return aligned[:CANDIDATE_LIMIT] if aligned else None


FALLBACK_BREEDS = {"toy_poodle": "푸들", "maltese_dog": "말티즈"}


def _poodle_or_maltese(preference: Dict[str, Any]) -> str:
    scores = {
        candidate["breed"]: candidate["matchScore"]
        for candidate in score_breeds(
            preference, top_n=len(BREEDS), ignore_constraints=True
        )
        if candidate["breed"] in FALLBACK_BREEDS
    }
    if scores.get("maltese_dog", 0) > scores.get("toy_poodle", 0):
        return FALLBACK_BREEDS["maltese_dog"]
    return FALLBACK_BREEDS["toy_poodle"]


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


def _to_response(
    data: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> BreedPreferenceRecommendationResponse:
    breed = _select_candidate(data.get("recommendation"), candidates)

    return BreedPreferenceRecommendationResponse(
        recommendation=breed["nameKo"],
        gender=_normalize_gender(data.get("gender")),
    )


def _fallback_response(
    candidates: List[Dict[str, Any]],
) -> BreedPreferenceRecommendationResponse:
    breed = candidates[0]
    return BreedPreferenceRecommendationResponse(
        recommendation=breed["nameKo"],
        gender="neutering",
    )


def _recommendation_schema(allowed: List[str]) -> Dict[str, Any]:
    return json_schema("breed_recommendation", "추천 품종과 성별", {
        "recommendation": {"type": "string", "enum": list(dict.fromkeys(allowed))},
        "gender": {"type": "string", "enum": ["male", "female", "neutering"]},
    })


PET_BREEDS: Dict[str, List[str]] = {
    "cat": ["한국 고양이", "레그돌", "터키시 앙고라", "러시안 블루"],
    "other": ["토끼", "앵무새"],
}
PET_FALLBACK: Dict[str, str] = {"cat": "한국 고양이", "other": "토끼"}
PET_LABELS: Dict[str, str] = {"cat": "고양이", "other": "개·고양이 외 반려동물"}

_PET_SYSTEM_PROMPT = json_text({
    "role": "유기동물 입양 매칭 및 입양 대상 추천 전문가",
    "objective": (
        "지원자의 PREF 선호도, AI 성격 분석, AI 면접 질문/답변 원문, 회원 프로필을 검토해 "
        "allowedBreeds 중 지원자에게 가장 적합한 품종 1종과 추천 성별을 결정한다."
    ),
    "rules": [
        "recommendation은 반드시 allowedBreeds 중 하나를 글자 그대로 쓴다.",
        "species에 맞는 돌봄 특성(활동량, 털 관리, 소음, 독립성, 필요한 공간)을 지원자의 "
        "부재 시간·주거 환경·알레르기·면접 답변과 비교해 고른다.",
        "자료에 없는 내용을 지어내지 않는다.",
        "gender는 male, female, neutering 중 하나만 쓴다. 근거가 없으면 neutering을 쓴다.",
        "설명 없이 outputFormat의 JSON 객체만 출력한다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {"recommendation": "한국 고양이", "gender": "neutering"},
    },
})


async def _recommend_fixed_species(
    species: str,
    record: AssessmentRecord,
    session=None,
) -> BreedPreferenceRecommendationResponse:
    allowed = PET_BREEDS[species]
    fallback = PET_FALLBACK[species]
    profile = _resolve_profile(record, session)
    interview_turns = await _load_interview_turns(record, session)
    try:
        data, response = await ainvoke_structured(LLM, [
            SystemMessage(content=_PET_SYSTEM_PROMPT),
            HumanMessage(content=json_text({
                "species": PET_LABELS[species],
                "applicantProfile": profile_object(profile)["profile"],
                "preferenceAnswers": preference_answers_object(record.preference)["preference"]["answers"],
                "aiFinalFeedback": record.personality_analysis,
                "interviewHistory": interview_turns,
                "allowedBreeds": allowed,
            })),
        ], _recommendation_schema(allowed))
        log_usage("recommendation.pet", response)
        if data is None:
            data = extract_json(response_text(response))
        requested = _normalize_text(data.get("recommendation"))
        breed = next((name for name in allowed if _normalize_text(name) == requested), None)
        gender = _normalize_gender(data.get("gender"))
    except Exception as e:
        logger.warning(
            "[breed_recommendation] %s 추천 LLM 실패, %s fallback 사용: %s: %s",
            species, fallback, type(e).__name__, e,
        )
        breed, gender = fallback, "neutering"

    if breed is None:
        logger.warning(
            "[breed_recommendation] %s 목록에 없는 추천, %s fallback 사용", species, fallback
        )
        breed = fallback
    return BreedPreferenceRecommendationResponse(recommendation=breed, gender=gender)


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
    schema = _recommendation_schema([candidate["nameKo"] for candidate in candidates])
    data, response = await ainvoke_structured(LLM, messages, schema)
    log_usage("recommendation.breed", response)
    if data is None:
        data = extract_json(response_text(response))
    return _to_response(data, candidates)


async def recommend_breed_by_assessment(
    assessment_id: str,
) -> BreedPreferenceRecommendationResponse:
    session = await resolve_session(assessment_id=assessment_id)
    if session is None:
        raise AssessmentNotFoundError(
            f"설문 결과가 없습니다: {assessment_id}"
        )

    record = await get_assessment(assessment_id)
    if record is None or not record.preference:
        raise AssessmentNotFoundError(
            f"PREF 검사 결과가 없거나 이미 소비되었습니다: {assessment_id}"
        )

    # 최종 피드백이 먼저 끝났다면 저장된 AI 성격 분석을 쓴다.
    # 아직이면 NEO/ANGER/PCLR 원점수와 프로필을 직접 LLM에 넘긴다.
    has_personality = bool(record.personality_analysis) or bool(
        record.neo and record.anger and record.pclr
    )
    if not has_personality:
        raise AssessmentNotFoundError(
            f"NEO/ANGER/PCLR 검사 또는 AI 성격 분석 결과가 없거나 이미 소비되었습니다: "
            f"{assessment_id}"
        )

    if session.species in PET_BREEDS:
        recommended = await _recommend_fixed_species(session.species, record, session)
        await clear_preference(assessment_id)
        return recommended

    # 품종 DB에서 조회해 Redis에 보관한 목록을 읽어, AI가 DB에 실제로 있는 품종 중에서
    # 고르게 한다. Redis가 비었으면 지금 바로 DB에서 받아와 저장한 뒤 쓴다.
    catalog = await load_rescue_breeds_from_redis()
    if catalog is None:
        try:
            await fetch_rescue_breeds()
            catalog = await load_rescue_breeds_from_redis()
        except Exception as e:
            logger.warning(
                "[breed_recommendation] 품종 DB 즉시 조회 실패, 특성표 후보 사용: %s: %s",
                type(e).__name__,
                e,
            )
    db_names = dog_breed_names(catalog)

    candidates = None
    if db_names:
        candidates = _db_candidates(record.preference, db_names)
        if not candidates:
            logger.warning(
                "[breed_recommendation] hard constraint 통과 품종 DB 후보 없음, 제약 무시 fallback 사용"
            )
            candidates = _db_candidates(
                record.preference, db_names, ignore_constraints=True
            )
    if candidates:
        logger.info(
            "[breed_recommendation] 품종 DB %d종 중 후보 %d종 사용: %s",
            len(db_names),
            len(candidates),
            [candidate["nameKo"] for candidate in candidates],
        )
    else:
        candidates = score_breeds(record.preference, top_n=CANDIDATE_LIMIT) or score_breeds(
            record.preference, top_n=CANDIDATE_LIMIT, ignore_constraints=True
        )
        logger.info(
            "[breed_recommendation] 품종 DB와 맞는 후보가 없어 특성표 후보 %d종 사용",
            len(candidates),
        )

    profile = _resolve_profile(record, session)
    interview_turns = await _load_interview_turns(record, session)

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

    # breed_traits.json의 한국어명은 일반 백엔드 품종 DB 이름과 다를 수 있으므로
    # 백엔드에서 받아 둔 품종 목록(breed.json)에서 가장 비슷한 이름으로 맞춰 반환한다.
    backend_name = await map_to_backend_breed(recommended.recommendation, catalog)
    if backend_name and backend_name != recommended.recommendation:
        recommended = recommended.model_copy(
            update={"recommendation": backend_name}
        )

    if recommended.recommendation not in db_names:
        fallback = _poodle_or_maltese(record.preference)
        logger.warning(
            "[breed_recommendation] 품종 DB에 없는 추천, 푸들/말티즈 fallback 사용: %s -> %s",
            recommended.recommendation,
            fallback,
        )
        recommended = recommended.model_copy(update={"recommendation": fallback})

    # 품종 추천은 한 번만 쓸 수 있도록 PREF를 소비한다.
    # NEO/ANGER/PCLR은 최종 피드백에서도 써야 하므로 건드리지 않는다.
    await clear_preference(assessment_id)

    return recommended
