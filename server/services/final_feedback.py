from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from ai.llm_output import extract_json, json_text
from server.schemas.interview import InterviewFinalRequest, InterviewFinalResponse
from server.schemas.session import InterviewTurn
from server.services.interview_session import clear_session, get_session, history_object
from server.services.context import personality_object, profile_object

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=800,
)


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
    turns: List[InterviewTurn] = session.history if session else []
    sources_used["interview_history"] = bool(turns)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=json_text(
            _input_object(profile, personality, turns, extra_note)
        )),
    ]
    response = await LLM.ainvoke(messages)
    raw_text = response.content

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
    print(summary)

    result = InterviewFinalResponse(
        applicant_id=applicant_id or session_id,
        session_id=session_id,
        summary=summary,
        question_count=len(turns),
        recommendation=recommendation,
        notes=(
            "프로필 + 성격검사 + 면접 기록을 종합한 최종 피드백입니다. "
            "세션이 삭제됩니다."
        ),
        session_cleared=True,
        sources_used=sources_used,
    )

    await clear_session(session_id)

    return result


def _make_recommendation(turns: List[InterviewTurn], summary: str) -> str:
    if not turns:
        return "면접 기록이 없어 판단할 수 없습니다. 추가 정보가 필요합니다."
    return (
        "면접 기록상 생활환경과 양육 태도를 조금 더 확인할 필요가 있으며, "
        "남은 질문이 있으면 이어진 상담에서 정리하는 것이 좋다."
    )
