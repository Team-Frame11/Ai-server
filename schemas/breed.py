from typing import Literal

from pydantic import BaseModel, Field

from schemas.frontend import FrontendRequestModel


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


# POST /api/v1/ai/interview/result가 돌려주는 품종 추천 항목.
# PREF 알고리즘 후보 + NEO/ANGER/PCLR·프로필 기반 성격 분석을 LLM이 종합해
# 견종 1종과 입양 대상의 성별/나이 범위/몸무게 범위를 정한다.
class BreedPreferenceRecommendationResponse(BaseModel):
    recommendation: str = Field(
        ...,
        description=(
            "LLM이 최종 추천한 견종명. breed_traits.json에서 고른 뒤 "
            "일반 백엔드 품종 DB(breed.json) 이름으로 맞춘 값이다."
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
        "recommendation": "토이푸들",
        "gender": "neutering",
        "min_age": 1,
        "max_age": 6,
        "min_weight": 2.0,
        "max_weight": 4.0,
    }}}
