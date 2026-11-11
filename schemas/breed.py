from typing import Literal

from pydantic import BaseModel, Field

from schemas.frontend import FrontendRequestModel


# 분석할 이미지 1장 (고유값 + 이미지 URL)
class BreedAnalyzeItem(FrontendRequestModel):
    id: int = Field(..., description="프론트엔드에서 발급한 고유값", examples=[1])
    url: str = Field(..., description="분석할 강아지 이미지 URL", examples=["https://image/a.jpg"])


# POST /api/ai/breed/analyze 요청 (개수는 매일 달라질 수 있음)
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


# POST /api/ai/breed/analyze 응답
class BreedAnalysisResponse(BaseModel):
    breeds: list[BreedResultItem]


# POST /api/ai/interview/result가 돌려주는 품종 추천 항목.
# PREF 알고리즘 후보 + NEO/ANGER/PCLR·프로필 기반 성격 분석을 LLM이 종합해
# 품종 DB(Redis)에 있는 견종 1종과 추천 성별을 정한다.
class BreedPreferenceRecommendationResponse(BaseModel):
    recommendation: str = Field(
        ...,
        description=(
            "LLM이 최종 추천한 견종명. 품종 DB(Redis)에서 고른 이름 그대로다."
        ),
        examples=["토이푸들"],
    )
    gender: Literal["male", "female", "neutering"] = Field(
        ...,
        description="추천 성별: male(수컷), female(암컷), neutering(중성화)",
        examples=["neutering"],
    )

    model_config = {"json_schema_extra": {"example": {
        "recommendation": "토이푸들",
        "gender": "neutering",
    }}}
