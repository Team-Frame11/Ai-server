from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from server.services.interview_session import (
    append_turn,
    get_turn_count,
    summary_for_prompt,
)
from server.schemas.interview import (
    InterviewRequest,
    InterviewResponse,
    InterviewTurn,
)

LLM = ChatOpenAI(
    model="nvidia/nemotron-3-nano-4b",
    base_url="http://localhost:1234/v1",
    api_key="dummy",
    max_tokens=500,
)

SYSTEM_PROMPT = """
너는 유기견 입양 상담 전문 AI다.
지금 단계에서는 이미 진행된 이전 질문/답변을 바탕으로 후속 질문을 하나 만들어야 한다.

반드시 다음 원칙을 지켜라.
1. 이전 질문/답변 기록을 근거로 이어서 묻는다.
2. 이미 충분히 확인된 내용을 반복해서 묻지 않는다.
3. 항상 한국어로 답변한다.
4. 다음 질문 생성을 위해서 질문은 딱 1개만 생성한다.
5. 적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).
6. 입양 적합성 판단에 필요한 정보(주거 공간/위치/직장/부재 시간/동거인/반려동물/알레르기,
   그리고 지원자의 성향이나 양육 태도)가 아직 부족하면 그 부분을 우선적으로 묻는다.
"""

# 후속 질문 생성 -> 반환
def generate_follow_up_question(payload: InterviewRequest) -> InterviewResponse:
    if payload.previous_turns:
        # 프론트가 넘겨준 [Q1]/[A1] 텍스트로 변환
        history_text = "\n\n".join(
            f"[Q{i}] {t.question}\n[A{i}] {t.answer or '답변 없음'}"
            for i, t in enumerate(payload.previous_turns, start=1)
        )
    else:
        history_text = summary_for_prompt(payload.applicant_id)

    last_answer = payload.current_answer or "답변 없음"

    # LLM에 넘길 입력(컨텍스트) 조립
    context = (
        f"이전 질문/답변 기록:\n{history_text}\n\n"
        f"가장 최근 답변:\n{last_answer}"
    )

    # 시스템 프롬프트 + 컨텍스트로 LLM 호출
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", context),
    ])

    chain = prompt | LLM

    response = chain.invoke({"context": context})
    message = response.content
    print(message)   # 서버 로그에 생성된 질문을 남긴다

    # 4) 이번 턴(질문 + 직전 답변)을 세션 기록에 추가
    turn = InterviewTurn(question=message, answer=last_answer)
    session = append_turn(payload.applicant_id, turn)

    # 5) 응답 구성
    recent_summary = history_text if history_text else "이전 맥락 없음"
    turn_index = get_turn_count(payload.applicant_id)   # 세션에 기록된 총 턴 수

    return InterviewResponse(
        applicant_id=payload.applicant_id,
        message=message,
        session_id=payload.applicant_id,
        notes="후속 질문 생성 완료. 이전 맥락을 반영해 이어서 질문합니다.",
        previous_turn_summary=recent_summary,
        turn_index=turn_index,
    )


def follow_up_from_history(
    applicant_id: str,
    previous_turns: list,
    current_answer: str | None = None,
) -> InterviewResponse:

    return generate_follow_up_question(
        InterviewRequest(
            applicant_id=applicant_id,
            profile=None,
            personality=None,
            current_answer=current_answer,
            previous_turns=previous_turns,
        )
    )