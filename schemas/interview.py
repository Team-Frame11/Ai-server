from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from services.assessment.scoring_rules import neo_json, anger_json, pclr_json
from models.session import InterviewTurn
from schemas.frontend import FrontendRequestModel

class ApplicantProfile(FrontendRequestModel):
    id: int = Field(..., description="식별자(PK)")
    living_space: Optional[str] = Field(None, description="주거 공간(예: 아파트/원룸/주택)")
    address: Optional[str] = Field(None, description="주소")
    workplace: Optional[str] = Field(None, description="직장")
    absence: Optional[float] = Field(None, description="하루 평균 부재 시간(시간)")
    has_housemate: Optional[bool] = Field(None, description="동거인 유무")
    has_pet: Optional[bool] = Field(None, description="현재 반려동물 유무")
    pet_count: Optional[int] = Field(None, description="반려동물 수")
    has_allergy: Optional[bool] = Field(None, description="알레르기 유무")
    has_child: Optional[bool] = Field(None, description="자녀 유무")
    has_experience: Optional[bool] = Field(None, description="반려(양육) 경험 유무")

    model_config = {"json_schema_extra": {"example": {
        "id": 1,
        "living_space": "아파트",
        "address": "서울시 강남구",
        "workplace": "A회사",
        "absence": 6,
        "has_housemate": False,
        "has_pet": False,
        "pet_count": None,
        "has_allergy": False,
        "has_child": False,
        "has_experience": True,
    }}}

# 성격검사 결과(json) 받기 위함
class PersonalityTestResult(FrontendRequestModel):
    raw: Optional[Dict[str, Any]] = None
    neo: Optional[List[int]] = None
    # 구 disc 자리: 선호/환경 검사 결과 (견종 매칭 등)
    preference: Optional[Dict[str, Any]] = None
    anger: Optional[List[int]] = None
    pclr: Optional[List[int]] = None
    summary: Optional[str] = None

# 첫 질문 생성 요청: applicant_id + 3가지 검사 답안(객체) + 프로필
# (첫 질문이므로 이전 질문/답변, current_answer는 받지 않는다)
class FirstQuestionRequest(FrontendRequestModel):
    # session_id만으로도 동작한다. 없으면 applicant_id의 진행 중 세션을
    # 재사용하거나 새로 발급하고, 응답의 applicant_id는 세션 소유자에서 채운다.
    applicant_id: Optional[str] = None
    # 최초 세션 발급 API에서 받은 session_id.
    # 없으면 applicant_id의 진행 중 세션을 재사용하거나 새로 발급한다.
    session_id: Optional[str] = None
    # 문항 key별 답안 객체 (예: {"responsibility": 4, ...})
    answers: Dict[str, Any] = Field(default_factory=dict)
    profile: Optional[ApplicantProfile] = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "answers": {
            "neo": {"responsibility": 4, "planning": 3, "emotionalStability": 5, "empathy": 4, "adaptability": 3},
            "anger": {"emotionControl": 3, "selfControl": 4, "impulseControl": 3, "stressManagement": 3, "frustrationTolerance": 4},
            "pclr": {"empathy": 2, "responsibility": 2, "selfControl": 1, "commitment": 2, "respectForLife": 2},
        },
        "profile": {
            "id": 1,
            "living_space": "아파트",
            "address": "서울시 강남구",
            "workplace": "A회사",
            "absence": 6,
            "has_housemate": False,
            "has_pet": False,
            "pet_count": None,
            "has_allergy": False,
            "has_child": False,
            "has_experience": True,
        },
    }}}

# 후속 질문 생성 요청: Redis 세션(session_id)에 저장된 질문/답변 이력 기반
class FollowUpRequest(FrontendRequestModel):
    # session_id만으로도 동작한다. 없으면 applicant_id의 진행 중 세션을 사용한다.
    applicant_id: Optional[str] = None
    # 통합 세션 키. 없으면 applicant_id의 진행 중 세션을 사용한다.
    session_id: Optional[str] = None
    # 직전 질문에 대한 지원자의 답변
    current_answer: str
    # Redis 세션 만료 시 대체용 이전 질문/답변 목록
    previous_turns: Optional[List[InterviewTurn]] = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "current_answer": "아침 저녁으로 하루 두 번 산책시킬 계획입니다.",
    }}}

# 기존 공용 요청
class InterviewRequest(FrontendRequestModel):
    applicant_id: str
    session_id: Optional[str] = None

    profile: Optional[ApplicantProfile] = None
    personality: Optional[PersonalityTestResult] = None
    current_answer: Optional[str] = None

    previous_turns: Optional[List[InterviewTurn]] = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "profile": {
            "id": 1,
            "living_space": "아파트",
            "address": "서울시 강남구",
            "workplace": "A회사",
            "absence": 6,
            "has_housemate": False,
            "has_pet": False,
            "pet_count": None,
            "has_allergy": False,
            "has_child": False,
            "has_experience": True,
        },
        "personalityAnalysis": {
            "NEO": {
                # "responsibility": ,
                # "planning": ,
                # "emotionalStability": ,
                # "empathy": ,
                # "adaptability": ,
                # "brief_analyze":
                "ex_neo": neo_json
            },
            "ANGER": {
                # "emotionControl":,
                # "selfControl":,
                # "impulseControl":,
                # "stressManagement":,
                # "frustrationTolerance":,
                # "brief_analyze":
                "ex_anger": anger_json
            },
            "PCLR": {
                # "empathy":,
                # "responsibility":,
                # "selfControl":,
                # "commitment":,
                # "respectForLife":,
                # "brief_analyze":
                "ex_pclr": pclr_json
            },
        },
        "current_answer": None,
    }}}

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
class InterviewFinalRequest(FrontendRequestModel):
    # session_id만으로도 동작한다. applicant_id는 소유자 검증용으로 함께 보낼 수 있다.
    applicant_id: Optional[str] = None
    # 최종 피드백을 만들 면접 세션
    session_id: Optional[str] = None
    finalize_reason: Optional[str] = None
    # 프론트가 종료 시점에 추가로 남기고 싶은 메모가 있으면 여기에 담을 수 있음
    extra_note: Optional[str] = None
    # 종합 판단에 쓸 자료들
    profile: Optional[ApplicantProfile] = None
    personality: Optional[PersonalityTestResult] = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "extra_note": "추가로 확인하고 싶은 사항은 없음",
        "profile": {
            "id": 1,
            "living_space": "아파트",
            "address": "서울시 강남구",
            "workplace": "A회사",
            "absence": 6,
            "has_housemate": False,
            "has_pet": False,
            "pet_count": None,
            "has_allergy": False,
            "has_child": False,
            "has_experience": True,
        },
    }}}


class InterviewFinalResponse(BaseModel):
    applicant_id: str
    session_id: str
    summary: str
    question_count: int
    recommendation: str
    notes: Optional[str] = None
    # 최종 피드백 후 세션은 삭제됌
    session_cleared: bool = True
    # 어떤 자료가 종합 판단에 실제로 들어갔는지
    sources_used: Dict[str, bool] = Field(default_factory=lambda: {
        "profile": False,
        "personality": False,
        "interview_history": False,
    })

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "summary": "주거 형태, 하루 부재 시간, 동거인/알레르기 여부, 반려동물 경험 등을 확인했다.",
        "question_count": 5,
        "recommendation": "남은 생활/시간 관련 항목을 정리한 뒤, 입양 상담 지속 여부를 판단할 수 있다.",
        "notes": "최종 피드백 생성 완료. 이후 세션이 삭제됩니다.",
        "session_cleared": True,
        "sources_used": {"profile": True, "personality": True, "interview_history": True},
    }}}
