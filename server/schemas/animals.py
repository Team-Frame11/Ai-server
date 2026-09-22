from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# 다른 백엔드에서 받는 유기견 1마리 정보
class LostAnimal(BaseModel):
    id: int
    img_url: str
    gender: str
    breed: str
    age: int
    weight: float
    neutering: bool

    model_config = {"json_schema_extra": {"example": {
        "id": 101,
        "img_url": "https://example.com/dog101.jpg",
        "gender": "male",
        "breed": "골든리트리버",
        "age": 3,
        "weight": 28.5,
        "neutering": True,
    }}}


# PREF 검사 6문항 답변 (server/services/questionnaire.py PREF 문항과 동일)
class PreferenceAnswers(BaseModel):
    sheddingTolerance: int = Field(..., ge=1, le=5, description="Q1 털 빠짐 감수도 (1~5)")
    activityPreference: int = Field(..., ge=1, le=5, description="Q2 원하는 활동량 (1~5)")
    noiseSensitivity: int = Field(..., ge=1, le=5, description="Q3 소리/울음 민감도 (1~5)")
    affectionStyle: str = Field(..., description="Q4 애정표현 선호: skinship | moderate | independent")
    livingSpace: str = Field(..., description="Q5 생활 공간: narrow | medium | large")
    preferredSize: str = Field(..., description="Q6 선호 크기: small | medium | large | any")


# 추천 요청 (다른 백엔드 서버 -> 이 AI 서버)
class BreedRecommendationRequest(BaseModel):
    applicant_id: str
    animals: List[LostAnimal] = Field(..., min_length=1, description="보호소 유기견 목록 (1마리 이상)")
    preference: PreferenceAnswers

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "animals": [
            {
                "id": 101,
                "img_url": "https://example.com/dog101.jpg",
                "gender": "male",
                "breed": "골든리트리버",
                "age": 3,
                "weight": 28.5,
                "neutering": True,
            },
            {
                "id": 102,
                "img_url": "https://example.com/dog102.jpg",
                "gender": "female",
                "breed": "말티즈 믹스",
                "age": 1,
                "weight": 4.2,
                "neutering": False,
            },
        ],
        "preference": {
            "sheddingTolerance": 4,
            "activityPreference": 3,
            "noiseSensitivity": 2,
            "affectionStyle": "skinship",
            "livingSpace": "medium",
            "preferredSize": "any",
        },
    }}}


# 추천 1건
class RecommendationItem(BaseModel):
    animal_id: int
    breed: str
    nameKo: str
    matchScore: float
    reason: str


# 추천 응답
class BreedRecommendationResponse(BaseModel):
    applicant_id: str
    recommendations: List[RecommendationItem]
    # "ai" = LLM 생성 추천, "algorithm" = LLM 실패 시 알고리즘 순위 fallback
    source: str
    # 알고리즘이 계산한 전체 순위 (디버깅/참고용)
    algorithmRanking: List[Dict[str, Any]] = Field(default_factory=list)
    notes: Optional[str] = None