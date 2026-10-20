from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from models.session import InterviewTurn
from schemas.frontend import FrontendRequestModel
from schemas.interview import ApplicantProfile


# 분석할 이미지 1장 (고유값 + 이미지 URL)
class BreedAnalyzeItem(FrontendRequestModel):
    id: int = Field(..., description="프론트엔드에서 발급한 고유값", examples=[1])
    url: str = Field(..., description="분석할 강아지 이미지 URL", examples=["https://image/a.jpg"])


# POST /api/v1/ai/breed/analyze 요청 (개수는 매일 달라질 수 있음)
class BreedAnalysisRequest(FrontendRequestModel):
    breeds: list[BreedAnalyzeItem]

# 분석 결과 1건 (고유값 + 판별된 품종 한국어명)
class BreedResultItem(BaseModel):
    id: int = Field(..., description="요청의 고유값과 동일", examples=[1])
    breed: str = Field(
        ...,
        description="이미지에서 판별된 품종의 한국어명 (breed_traits.json nameKo로 변환, 특성표에 없으면 원본 label)",
        examples=["골든리트리버"],
    )


# POST /api/v1/ai/breed/analyze 응답
class BreedAnalysisResponse(BaseModel):
    breeds: list[BreedResultItem]


# POST /api/v1/ai/breeds/recommend 요청
# session_id 또는 applicant_id 둘 중 하나만 보내면 된다.
# - applicant_id: 일반 백엔드가 유일하게 확실히 아는 값. Redis의
#   applicant:{applicant_id}:active_session 인덱스로 현재 session_id를 찾는다.
# - session_id: 이미 발급받아 저장해 둔 경우.
# 둘 다 있으면 session_id를 우선하고 소유자 일치를 검증한다.
class BreedPreferenceRecommendationRequest(FrontendRequestModel):
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "통합 세션 ID. 이것만 보내면 Redis에서 PREF·NEO/ANGER/PCLR·"
            "AI 성격 분석·AI 면접 기록·프로필을 모두 조회해 추천한다."
        ),
        examples=["b7d1e2c3-4a5f-6789-abcd-ef0123456789"],
    )
    assessment_id: Optional[str] = Field(
        default=None,
        description="(하위 호환) 검사 결과 ID. 새 흐름에서는 session_id와 같은 값이다.",
        examples=["b7d1e2c3-4a5f-6789-abcd-ef0123456789"],
        json_schema_extra={"deprecated": True},
    )
    applicant_id: Optional[str] = Field(
        default=None,
        description=(
            "사용자 식별자. session_id를 저장하지 않았다면 이것만 보내면 된다. "
            "Redis의 active_session 인덱스로 현재 session_id를 찾아 추천한다."
        ),
        examples=["user-1"],
    )
    previous_turns: Optional[List[InterviewTurn]] = Field(
        default=None,
        description=(
            "(하위 호환) 세션에 면접 기록이 없을 때만 쓰는 질문/답변 목록. "
            "session_id를 쓰면 생략한다."
        ),
        json_schema_extra={"deprecated": True},
    )
    profile: Optional[ApplicantProfile] = Field(
        default=None,
        description="(선택) 요청 시점의 프로필. 없으면 검사 제출 때 저장된 프로필을 사용한다.",
        json_schema_extra={"deprecated": True},
    )

    @model_validator(mode="after")
    def _require_identifier(self):
        if not (self.session_id or self.applicant_id or self.assessment_id):
            raise ValueError(
                "session_id 또는 applicant_id 중 하나는 필요합니다. "
                "(하위 호환으로 assessment_id도 허용)"
            )
        return self

    model_config = {"json_schema_extra": {"examples": [
        # 일반 백엔드처럼 session_id를 저장하지 않는 경우
        {"applicant_id": "user-1"},
        # 이미 발급받은 session_id를 가지고 있는 경우
        {"session_id": "b7d1e2c3-4a5f-6789-abcd-ef0123456789"},
    ]}}


# POST /api/v1/ai/breeds/recommend 응답
# PREF 알고리즘 후보 + NEO/ANGER/PCLR·프로필 기반 성격 분석을 LLM이 종합해
# 견종 1종과 입양 대상의 성별/나이 범위/몸무게 범위를 정한다.
class BreedPreferenceRecommendationResponse(BaseModel):
    recommendation: str = Field(
        ...,
        description="breed_traits.json에 있는 견종 중 LLM이 최종 추천한 한국어명",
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
        "recommendation": "토이푸들",
        "gender": "neutering",
        "min_age": 1,
        "max_age": 6,
        "min_weight": 2.0,
        "max_weight": 4.0,
    }}}
