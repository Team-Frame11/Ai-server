from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.client import create_llm
from services.llm.json_utils import extract_json, json_text
from models.session import InterviewTurn
from schemas.interview import InterviewFinalRequest, InterviewFinalResponse
from services.llm.context import personality_object, profile_object
from services.interview.session import clear_session, get_session, history_object, normalize_applicant_id
from services.session_errors import SessionOwnerMismatchError

logger = logging.getLogger(__name__)

LLM = create_llm(800)


# 시스템 프롬프트도 이름 붙은 JSON 객체로 전달한다.
SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 상담 전문가",
    "task": (
        "모든 과정(성격검사, 지원자 프로필, AI 면접)이 끝난 뒤, "
        "지원자의 입양 적합성에 대한 최종 피드백을 작성한다."
    ),
    "rules": [
        "지원자 프로필(주거/생활환경), 성격검사 결과, 면접 질문/답변 기록 세 가지를 "
        "모두 근거로 종합한다.",
        "자료에 없는 내용을 새로 지어내지 않는다. 어떤 자료가 비어 있으면 "
        "그 부분은 언급하지 않는다.",
        "항상 한국어로 답변한다.",
        "확인된 사실 요약 → 긍정 요소 → 보완이 필요한 점/확인 필요 사항 순으로 담는다.",
        "너무 길지 않게, 핵심만 요약한다. (3~5문장 정도)",
        "성격검사 점수는 해석에 활용하되 점수를 그대로 나열하지는 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "description": "아래 키만 가진 JSON 객체만 출력한다. 다른 문장은 쓰지 않는다.",
        "example": {
            "summary": "확인된 사실/긍정 요소/보완 점을 담은 3~5문장 요약",
            "recommendation": "입양 상담 관점의 다음 단계 제안 (1문장)",
        },
        "keys": {
            "summary": "프로필 + 성격검사 + 면접 기록을 종합한 최종 요약 (3~5문장)",
            "recommendation": "입양 상담 관점에서의 한 줄 제안 (1문장)",
        },
    },
})

# 전체 입력 값들(AI 면접, 여러 검사들, 프로필) 모아두는 함수
def _input_object(
    profile,
    personality,
    turns: List[InterviewTurn],
    extra_note: Optional[str],
) -> Dict[str, Any]:

    input_obj: Dict[str, Any] = {}
    input_obj.update(profile_object(profile))
    input_obj.update(personality_object(personality))
    input_obj.update(history_object(turns))
    if extra_note:
        input_obj["extraNote"] = extra_note
    return input_obj


# LLM을 쓸 수 없을 때 자료만으로 만드는 최종 요약
def _fallback_summary(
    sources_used: Dict[str, bool],
    turns: List[InterviewTurn],
) -> str:
    used: List[str] = []
    if sources_used.get("profile"):
        used.append("지원자 프로필")
    if sources_used.get("personality"):
        used.append("성격검사 결과")
    if sources_used.get("interview_history"):
        used.append(f"면접 기록 {len(turns)}턴")

    if not used:
        return "제공된 자료가 없어 최종 요약을 만들지 못했습니다. 추가 정보가 필요합니다."

    return (
        "AI 최종 요약을 생성하지 못했습니다. 다만 "
        + ", ".join(used)
        + "을(를) 바탕으로 상담을 마무리했으며, 남은 확인 사항은 이어진 상담에서 "
        "정리하는 것이 좋습니다."
    )


# 최종 피드백 생성: 프로필 + 성격검사 + 면접 기록을 종합한 뒤 세션 삭제
async def generate_final_feedback(
    session_id: str,
    applicant_id: str | None = None,
    extra_note: str | None = None,
    profile=None,
    personality=None,
) -> InterviewFinalResponse:

    sources_used: Dict[str, bool] = {
        "profile": profile is not None,
        "personality": personality is not None,
        "interview_history": False,  # 세션 조회 후 확정
    }

    session = await get_session(session_id)
    request_owner = normalize_applicant_id(applicant_id)
    session_owner = normalize_applicant_id(session.applicant_id) if session else None
    if request_owner and session_owner and session_owner != request_owner:
        raise SessionOwnerMismatchError(
            f"session_id={session_id}는 applicant_id={session_owner}의 세션입니다. "
            f"요청 applicant_id={request_owner}"
        )
    turns: List[InterviewTurn] = session.history if session else []
    sources_used["interview_history"] = bool(turns)

    summary: str
    recommendation: str
    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(
                _input_object(profile, personality, turns, extra_note)
            )),
        ]
        response = await LLM.ainvoke(messages)
        raw_text = response.content or ""

        summary = raw_text.strip()
        recommendation = _make_recommendation(turns, summary)
        try:
            data = extract_json(raw_text)
            llm_summary = str(data.get("summary") or "").strip()
            llm_recommendation = str(data.get("recommendation") or "").strip()
            if llm_summary:
                summary = llm_summary
            if llm_recommendation:
                recommendation = llm_recommendation
        except Exception:
            pass

        if not summary:
            raise ValueError("LLM 응답이 비어 있다")
    except Exception as e:
        # LLM 실패해도 면접 종료는 정상 처리한다(세션도 정리).
        logger.warning(
            "[final_feedback] LLM 최종 피드백 실패, 자료 기반 fallback 사용: %s: %s",
            type(e).__name__, e,
        )
        summary = _fallback_summary(sources_used, turns)
        recommendation = _make_recommendation(turns, summary)

    logger.info("[final_feedback] 최종 피드백 생성 완료 (turns=%d)", len(turns))

    # 통합 세션(검사지 + 면접)이면 품종 추천/최종 피드백을 위해 남겨 둔다.
    unified_session = bool(session is not None and session.assessment.assessment_id)
    if unified_session:
        notes = (
            "프로필 + 성격검사 + 면접 기록을 종합한 최종 피드백입니다. "
            "검사지/면접 통합 세션이므로 이후 품종 추천을 위해 세션을 유지합니다."
        )
    else:
        notes = (
            "프로필 + 성격검사 + 면접 기록을 종합한 최종 피드백입니다. "
            "세션이 삭제됩니다."
        )

    result = InterviewFinalResponse(
        applicant_id=(
            applicant_id
            or (session.applicant_id if session is not None else None)
            or session_id
        ),
        session_id=session_id,
        summary=summary,
        question_count=len(turns),
        recommendation=recommendation,
        notes=notes,
        session_cleared=not unified_session,
        sources_used=sources_used,
    )

    if not unified_session:
        await clear_session(session_id)

    return result


# 면접 기록 기반 다음 단계 제안 문구 생성
def _make_recommendation(turns: List[InterviewTurn], summary: str) -> str:
    if not turns:
        return "면접 기록이 없어 판단할 수 없습니다. 추가 정보가 필요합니다."
    return (
        "면접 기록상 생활환경과 양육 태도를 조금 더 확인할 필요가 있으며, "
        "남은 질문이 있으면 이어진 상담에서 정리하는 것이 좋다."
    )
