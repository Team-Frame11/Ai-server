from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from server.services.interview_session import append_turn
from server.schemas.interview import (
    ApplicantProfile,
    PersonalityTestResult,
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

# LLM 이해를 위한 프로필 텍스트 변환
def _profile_text(profile: ApplicantProfile) -> str:
    if profile is None:
        return "(지원자 기본정보가 없습니다. 질문을 생성하되, 추가 확인이 필요합니다.)"

    parts: List[str] = []
    if profile.name:
        parts.append(f"이름: {profile.name}")
    if profile.age is not None:
        parts.append(f"나이: {profile.age}")
    if profile.housing:
        h = profile.housing
        housing = h.housing_type or "미입력"
        city = h.location_city or "미입력"
        region = h.location_region or "미입력"
        parts.append(f"주거 공간: {housing}")
        parts.append(f"위치: {city}, {region}")
    if profile.lifestyle:
        l = profile.lifestyle
        parts.append(f"직업/근무 형태: {l.job or '미입력'} / {l.work_pattern or '미입력'}")
        parts.append(
            f"하루 평균 부재 시간: {l.daily_absence_hours}시간"
            if l.daily_absence_hours is not None
            else "하루 평균 부재 시간: 미입력"
        )
        parts.append(f"동거인: {l.household_members or '미입력'}")
        parts.append(
            f"현재 반려동물 수: {l.existing_pets}"
            if l.existing_pets is not None
            else "현재 반려동물 수: 미입력"
        )
        parts.append(f"알레르기 유무: {l.allergies or '미입력'}")
    parts.append(
        "상세 프로필 정보는 백엔드 API "
        f"{profile.profile_backend_api_url.format(applicant_id=profile.applicant_id)} "
        "에서도 조회할 수 있습니다."
    )
    return "\n".join(parts)

# LLM 이해를 위한 성격검사 텍스트 변환
def _personality_text(personality: PersonalityTestResult) -> str:
    parts: List[str] = []

    if personality.summary:
        parts.append(f"성격검사 해석 요약:\n{personality.summary}")

    def _list(name: str, values: list) -> str:
        """점수 리스트가 비어 있으면 빈 문자열, 있으면 '이름: 1, 2, 3' 형태 반환."""
        if not values:
            return ""
        return f"{name}: {', '.join(map(str, values))}"

    neo = _list("NEO(1~5)", personality.neo)
    disc = _list("DISC(1~5)", personality.disc)
    anger = _list("공격성향(1~4)", personality.anger)
    pclr = _list("PCL-R(0~2)", personality.pclr)

    if neo or disc or anger or pclr:
        parts.append("성격검사 점수(원점수):")
        if neo:
            parts.append(neo)
        if disc:
            parts.append(disc)
        if anger:
            parts.append(anger)
        if pclr:
            parts.append(pclr)

    return "\n".join(parts)

# 첫 질문 생성(지원자 프로필 + 성격검사 결과)
def generate_first_question(payload: InterviewRequest) -> InterviewResponse:
    profile = payload.profile
    personality = payload.personality

    # 지원자 정보와 성격검사 결과 텍스트 변환
    profile_text = _profile_text(profile)
    personality_text = _personality_text(personality) if personality else "성격검사 결과 없음"

    # LLM에 넘길 컨텍스트 조립
    context = (
        f"지원자 정보:\n{profile_text}\n\n"
        f"성격검사 결과:\n{personality_text}"
    )

    # LLM 역할 지정
    system_prompt =    """
    너는 유기견 입양 상담 전문 AI다.
    지금 단계에서는 지원자 정보의 첫 인상을 파악하고,
    입양 적합성 판단에 도움이 될 첫 번째 질문을 하나 만들어야 한다.

    반드시 다음 원칙을 지켜라.
    1. 지원자의 정보(주거 공간/위치/직장/부재 시간/동거인/반려동물 유무/알레르기,
       그리고 성격검사 결과)를 근거로 판단한다.
    2. 근거 없는 내용을 추측하지 않는다.
    3. 항상 한국어로 답변한다.
    4. 다음 질문 생성을 위해서 질문은 딱 1개만 생성한다.
    5. 적절한 공감 한마디와 함께 질문을 제시한다(총 2마디 느낌).
    6. 첫 질문이므로 너무 한 번에 많은 것을 묻지 말고, 지원자 상황을 더 잘 이해하기 위한
       핵심 질문 1개로 시작한다.
    7. 성격검사 결과는 '점수'뿐 아니라 '어떤 성향이 강하다/약하다'처럼 해석된 맥락이 있으면
       그 해석도 참고한다. 다만 점수를 그대로 인용하거나 판단 문구를 만들어내지는 말고,
       질문 방향을 잡는 데만 활용한다.
    """

    # (시스템 프롬프트 + 사용자 입력) 프롬프트
    # 프롬프트 -> LLM 체인 구성
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{context}\n\n현재 답변(있다면):\n{current_answer}"),
    ])

    chain = prompt | LLM

    response = chain.invoke({
        "context": context,
        "current_answer": payload.current_answer or "아직 답변 없음",
    })

    message = response.content
    print(message)

    # 생성된 질문을 세션 기록에 추가
    turn = InterviewTurn(question=message)
    session = append_turn(payload.applicant_id, turn)

    return InterviewResponse(
        applicant_id=payload.applicant_id,
        message=message,
        session_id=payload.applicant_id,
        notes="첫 질문 생성 완료. 이후 follow-up으로 이어가세요.",
        turn_index=1,
    )