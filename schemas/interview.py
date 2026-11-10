from typing import Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, Field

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
    raw: Optional[Dict[str, object]] = None
    neo: Optional[List[int]] = None
    # 구 disc 자리: 선호/환경 검사 결과 (견종 매칭 등)
    preference: Optional[Dict[str, object]] = None
    anger: Optional[List[int]] = None
    pclr: Optional[List[int]] = None
    summary: Optional[str] = None

# 첫 질문 생성 요청: assessment_id 하나로 Redis의 설문 답안 + 프로필을 조회한다.
# (첫 질문이므로 이전 질문/답변은 받지 않는다)
class FirstQuestionRequest(FrontendRequestModel):
    # 설문 제출 때 발급된 검사 ID. 이 값으로 설문 답안/프로필을 꺼내
    # 첫 질문을 만든다.
    assessment_id: str = Field(
        ...,
        description="설문 제출로 발급된 assessment_id",
    )
    # (선택) 요청에 직접 담아 보내는 문항 key별 답안 객체.
    # 없으면 Redis에 저장된 설문 답안을 사용한다.
    answers: Dict[str, object] = Field(default_factory=dict)
    profile: Optional[ApplicantProfile] = None

    model_config = {"json_schema_extra": {"example": {
        "assessment_id": "320b75fa-d43c-49ba-aa40-a12e63be80f8",
    }}}

# 후속 질문 생성 요청: assessment_id의 검사 번들에 저장된
# 설문 답안 + 프로필 + 이전 질문/답변 이력을 근거로 다음 질문을 만든다.
class FollowUpRequest(FrontendRequestModel):
    # 설문 제출 때 발급된 검사 ID
    assessment_id: str = Field(
        ...,
        description="설문 제출로 발급된 assessment_id",
    )
    # 직전 질문에 대한 지원자의 답변 (프론트 계약: {"answer": "~~~~~"})
    answer: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("answer", "current_answer", "currentAnswer"),
        description="직전 질문에 대한 지원자의 답변",
    )
    # Redis 세션 만료 시 대체용 이전 질문/답변 목록
    previous_turns: Optional[List[InterviewTurn]] = None

    model_config = {"json_schema_extra": {"example": {
        "assessment_id": "320b75fa-d43c-49ba-aa40-a12e63be80f8",
        "answer": "아침 저녁으로 하루 두 번 산책시킬 계획입니다.",
    }}}


# 최종 결과 요청: assessment_id 하나로
# 최종 피드백 + 품종 추천을 한 번에 받는다.
class InterviewResultRequest(FrontendRequestModel):
    # 설문 제출 때 발급된 검사 ID. 설문/면접/최종 결과가 모두 이 키에 묶여 있다.
    assessment_id: str = Field(
        ...,
        description="설문 제출로 발급된 assessment_id",
    )

    model_config = {"json_schema_extra": {"example": {
        "assessment_id": "320b75fa-d43c-49ba-aa40-a12e63be80f8",
    }}}


# 최종 결과 응답: LLM 최종 피드백 문장 + 일반 백엔드 품종 DB(breed.json) 기준 견종 추천.
class InterviewResultResponse(BaseModel):
    total_verdict: str = Field(
        ...,
        description="설문·프로필·AI 면접을 종합한 최종 피드백 문장",
        examples=[
            "최종 판정: 적격. 설문과 면접을 종합하면 돌봄 계획이 구체적이고 "
            "책임감이 높아 입양 적합으로 판단됩니다."
        ],
    )
    total: bool = Field(
        ...,
        description=(
            "AI 최종 판정 기준 면접 합격 여부. 적격/조건부 적격이면 true, "
            "보류/부적격이면 false"
        ),
        examples=[True],
    )
    recommendation: str = Field(
        ...,
        description=(
            "추천 견종명. breed_traits.json에서 고른 뒤 일반 백엔드 품종 "
            "DB(breed.json) 목록과 LLM으로 매칭해 맞춘 값이다."
        ),
        examples=["토이푸들"],
    )
    gender: Literal["male", "female", "neutering"] = Field(
        ...,
        description="추천 성별: male(수컷), female(암컷), neutering(중성화)",
        examples=["neutering"],
    )
    min_age: int = Field(
        ..., ge=0, le=25, description="추천 최소 나이(연)", examples=[1]
    )
    max_age: int = Field(
        ..., ge=0, le=25, description="추천 최대 나이(연)", examples=[6]
    )
    min_weight: float = Field(
        ..., gt=0, le=100, description="추천 최소 몸무게(kg)", examples=[2.0]
    )
    max_weight: float = Field(
        ..., gt=0, le=100, description="추천 최대 몸무게(kg)", examples=[4.0]
    )

    model_config = {"json_schema_extra": {"example": {
        "total_verdict": (
            "최종 판정: 적격. 설문과 면접을 종합하면 돌봄 계획이 구체적이고 "
            "책임감이 높아 입양 적합으로 판단됩니다."
        ),
        "total": True,
        "recommendation": "토이푸들",
        "gender": "neutering",
        "min_age": 1,
        "max_age": 6,
        "min_weight": 2.0,
        "max_weight": 4.0,
    }}}
