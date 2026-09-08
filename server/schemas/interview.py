from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# 주거 공간 관련 정보
class HousingInfo(BaseModel):
    housing_type: Optional[str] = None  # 예: 아파트, 주택, 원룸 등
    location_city: Optional[str] = None  # 시 단위
    location_region: Optional[str] = None  # 도 단위

# 생활 정보(입양 적합성 판단을 위함)
class LifestyleInfo(BaseModel):
    job: Optional[str] = None # 직업
    work_pattern: Optional[str] = None # 예: 출퇴근 시간, 재택 여부 등
    daily_absence_hours: Optional[float] = None  # 하루 평균 부재 시간(시간 단위)
    household_members: Optional[str] = None  # 동거인 구성
    existing_pets: Optional[int] = None  # 현재 반려동물 수
    allergies: Optional[str] = None  # 본인/동거인 알레르기 유무

# 지원자 기본정보 + 생활환경 + 상세 프로필 조회 API URL
class ApplicantProfile(BaseModel):
    applicant_id: str
    name: Optional[str] = None
    age: Optional[int] = None
    housing: Optional[HousingInfo] = None
    lifestyle: Optional[LifestyleInfo] = None

    profile_backend_api_url: str = "https://api.internal.example.com/v1/profiles/{applicant_id}"

# 성격검사 결과(json) 받기 위함
class PersonalityTestResult(BaseModel):
    raw: Optional[Dict[str, Any]] = None
    neo: Optional[List[int]] = None
    disc: Optional[List[int]] = None
    anger: Optional[List[int]] = None
    pclr: Optional[List[int]] = None
    summary: Optional[str] = None

# 면접의 턴을 담음
class InterviewTurn(BaseModel):
    question: str
    answer: Optional[str] = None
    createdAt: Optional[str] = None

# 면접 전체 기록
class InterviewHistory(BaseModel):
    turns: List[InterviewTurn] = Field(default_factory=list)

# 후속 / 첫 질문 생성 API로 보내는 요청 데이터
class InterviewRequest(BaseModel):
    applicant_id: str
    profile: ApplicantProfile
    personality: PersonalityTestResult
    current_answer: Optional[str] = None

    previous_turns: Optional[List[InterviewTurn]] = None

# 질문 생성 API가 돌려주는 응답 데이터
class InterviewResponse(BaseModel):
    applicant_id: str
    message: str
    session_id: str
    personality_verdict_summary: Optional[str] = None
    notes: Optional[str] = None
    previous_turn_summary: Optional[str] = None
    turn_index: Optional[int] = None

# 면접 종료 API로 보내는 요청 데이터
class InterviewFinalRequest(BaseModel):
    applicant_id: str
    finalize_reason: Optional[str] = None
    # 프론트가 종료 시점에 추가로 남기고 싶은 메모가 있으면 여기에 담을 수 있다
    extra_note: Optional[str] = None


class InterviewFinalResponse(BaseModel):
    """면접 종료(finalize) API가 돌려주는 응답 데이터.

    session_cleared 가 True 라는 것은 "이 면접이 끝나서 세션이 삭제됐다"는 의미다.
    """
    applicant_id: str
    session_id: str
    summary: str
    question_count: int
    recommendation: str
    notes: Optional[str] = None
    # 최종 피드백 후 세션은 삭제된다
    session_cleared: bool = True

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "session_id": "user-1",
        "summary": "주거 형태, 하루 부재 시간, 동거인/알레르기 여부, 반려동물 경험 등을 확인했다.",
        "question_count": 5,
        "recommendation": "남은 생활/시간 관련 항목을 정리한 뒤, 입양 상담 지속 여부를 판단할 수 있다.",
        "notes": "최종 피드백 생성 완료. 이후 세션이 삭제됩니다.",
        "session_cleared": True,
    }}}