from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from server.schemas.interview import InterviewFinalResponse, InterviewTurn
from server.services.interview_session import (
    build_full_history,
    get_turn_count,
    wipe_session,
)

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=600,
)

SYSTEM_PROMPT = """
너는 유기견 입양 상담 전문 AI다.
지금은 면접이 끝난 뒤, 진행된 질문/답변 기록을 바탕으로 짧은 최종 피드백을 작성해야 한다.

반드시 다음 원칙을 지켜라.
1. 저장된 질문/답변 기록을 근거로 요약한다.
2. 기록에 없는 내용을 새로 지어내지 않는다.
3. 항상 한국어로 답변한다.
4. 너무 길지 않게, 핵심만 요약한다.
5. 마지막에는 입양 상담 관점에서 간단히 recommendation을 한 문장으로 제시한다.
"""

# 최종 피드백
def generate_final_feedback(applicant_id: str, extra_note: str | None = None) -> InterviewFinalResponse:
    # 면접 기록 꺼냄
    turns = build_full_history(applicant_id)
    question_count = get_turn_count(applicant_id)

    # LLM이 읽기 좋은 [Q1]/[A1] 텍스트로 변환
    history_lines: list[str] = []
    for i, turn in enumerate(turns, start=1):
        question = turn.question
        answer = turn.answer or "답변 없음"
        history_lines.append(f"[Q{i}] {question}\n[A{i}] {answer}")

    history_text = "\n\n".join(history_lines) if history_lines else "면접 기록이 없습니다."

    # LLM에 넘길 컨텍스트 조립
    context = f"면접 기록:\n{history_text}"
    if extra_note:
        context += f"\n\n추가 메모:\n{extra_note}"

    # 시스템 프롬프트 + 컨텍스트로 LLM 호출
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", context),
    ])

    chain = prompt | LLM
    response = chain.invoke({"context": context})

    summary = response.content.strip()
    print(summary)

    # recommendation 문장 만듬
    recommendation = _make_recommendation_from_history(turns, summary)

    # 응답 객체 생성
    result = InterviewFinalResponse(
        applicant_id=applicant_id,
        session_id=applicant_id,
        summary=summary,
        question_count=question_count,
        recommendation=recommendation,
        notes="최종 피드백 생성 완료. 이후 세션이 삭제됩니다.",
        session_cleared=True,
    )

    # 면접이 끝남 -> 세션 삭제
    wipe_session(applicant_id)

    return result

# 최종 recommendation 문장 만듬
def _make_recommendation_from_history(
    turns: list[InterviewTurn],
    summary: str,
) -> str:
    if not turns:
        return "면접 기록이 없어 판단할 수 없습니다. 추가 정보가 필요합니다."

    return (
        "면접 기록상 생활환경과 양육 태도를 조금 더 확인할 필요가 있으며, "
        "남은 질문이 있으면 이어진 상담에서 정리하는 것이 좋다."
    )