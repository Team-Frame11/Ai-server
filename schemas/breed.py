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


# POST /api/v1/breeds/recommend 요청 (PREF 검사 결과를 assessment_id로 Redis에서 꺼내 쓴다)
class BreedPreferenceRecommendationRequest(FrontendRequestModel):
    assessment_id: str = Field(
        ...,
        description="검사 제출(/api/v1/ai/assessment/questionnaire/compute)로 받은 assessment_id",
        examples=["3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c"],
    )


# POST /api/v1/breeds/recommend 응답 (PREF 답변 기반 알고리즘 1순위 견종)
class BreedPreferenceRecommendationResponse(BaseModel):
    recommendation: str = Field(
        ..., description="PREF 답변으로 알고리즘이 고른 최우선 견종 한국어명", examples=["토이푸들"]
    )
