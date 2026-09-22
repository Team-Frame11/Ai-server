from __future__ import annotations

from typing import Any, Dict, List, Optional  # noqa: F401 (Any는 preference에서 사용)

from pydantic import BaseModel, Field

from server.schemas.interview import ApplicantProfile
from server.schemas.session import InterviewTurn

# 성격 검사를 API로 보내는 요청 데이터
class PersonalityTestRequest(BaseModel):
    neo: List[int] = Field(..., min_length=5, max_length=5)     # 1~5
    anger: List[int] = Field(..., min_length=5, max_length=5)   # 1~4
    pclr: List[int] = Field(..., min_length=5, max_length=5)    # 0~2
    preference: Dict[str, Any] = Field(default_factory=dict)
    # AI 성격 분석에 함께 쓸 회원 상세 프로필
    profile: Optional[ApplicantProfile] = None

    model_config = {"json_schema_extra": {"example": {
        "neo": [4, 3, 5, 4, 3],
        "anger": [3, 4, 3, 3, 4],
        "pclr": [2, 2, 1, 2, 2],
        "preference": {
            "sheddingTolerance": 4,
            "activityPreference": 3,
            "noiseSensitivity": 2,
            "affectionStyle": "skinship",
            "livingSpace": "medium",
            "preferredSize": "any",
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


# AI가 분석한 성격 항목 1개 (NEO/ANGER/PCLR 문항별)
class TraitAnalysis(BaseModel):
    key: str
    label: str
    category: str
    score: float
    level: str
    analysis: str


# AI 성격 분석 결과 (PREF·회원정보 제외, 3개 검사 + AI 면접을 AI로 분석)
class PersonalityAnalysisAI(BaseModel):
    analysisSource: str
    traits: List[TraitAnalysis]
    overallSummary: str
    # 반려동물 궁합용 성격 벡터 (0~100). 견종 추천에 사용됌
    profileVector: Optional[Dict[str, float]] = None

    model_config = {"json_schema_extra": {"example": {
        "analysisSource": "ai",
        "traits": [
            {
                "key": "responsibility",
                "label": "책임감",
                "category": "neo",
                "score": 75.0,
                "level": "높음",
                "analysis": "책임감 점수가 높아 식사와 산책 등 기본 양육을 꾸준히 해낼 것으로 보입니다.",
            }
        ],
        "overallSummary": "검사 3개 + 면접을 종합한 성격 요약 (3~5문장)",
        "profileVector": {
            "activityCapacity": 70.0,
            "noiseTolerance": 55.0,
            "affectionNeed": 80.0,
            "careCapacity": 65.0,
        },
    }}}


# 종합 판정 (알고리즘이 계산한 입양 적합성 판정)
class VerdictItem(BaseModel):
    overall: float
    grade: str
    gradeComment: str
    flags: List[str] = Field(default_factory=list)

    model_config = {"json_schema_extra": {"example": {
        "overall": 63.2,
        "grade": "조건부 적격",
        "gradeComment": "보완 필요",
        "flags": ["50점 미만: NEO-PI"],
    }}}


# 성격검사 결과 API가 돌려주는 응답 데이터
class PersonalityTestResponse(BaseModel):
    # PREF를 제외한 3개 검사(NEO/ANGER/PCLR)를 AI가 분석한 항목별 결과
    personalityAnalysis: PersonalityAnalysisAI
    # 입양 적합성 판정은 알고리즘이 계산
    verdict: VerdictItem
    breedRecommendation: Optional[Dict[str, Any]] = None
    preferenceMatching: Optional[Dict[str, Any]] = None
    raw_request: Optional[Dict[str, Any]] = None

class PersonalityRecommendationRequest(BaseModel):
    applicant_id: str
    neo: List[int] = Field(..., min_length=5, max_length=5)     # 1~5
    anger: List[int] = Field(..., min_length=5, max_length=5)   # 1~4
    pclr: List[int] = Field(..., min_length=5, max_length=5)    # 0~2
    # 추천에 함께 고려할 PREF 선호 답변 (없어도 성격만으로 추천)
    preference: Dict[str, Any] = Field(default_factory=dict)
    # AI 성격 분석에 함께 쓸 회원 상세 프로필 (선택)
    profile: Optional[ApplicantProfile] = None
    # AI 면접 기록: session_id(Redis) 또는 previous_turns 중 하나로 넘긴다.
    session_id: Optional[str] = None
    previous_turns: Optional[List[InterviewTurn]] = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "neo": [4, 3, 5, 4, 3],
        "anger": [3, 4, 3, 3, 4],
        "pclr": [2, 2, 1, 2, 2],
        "preference": {
            "sheddingTolerance": 4,
            "activityPreference": 3,
            "noiseSensitivity": 2,
            "affectionStyle": "skinship",
            "livingSpace": "medium",
            "preferredSize": "any",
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
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "previous_turns": [
            {
                "question": "반려동물과 함께 지내면 하루 일과가 어떻게 달라질 것 같으세요?",
                "answer": "아침에 산책시키고, 퇴근 후에 저녁 산책을 할 계획입니다.",
            },
            {
                "question": "집을 비우는 시간은 어느 정도인가요?",
                "answer": "평일엔 6시간 정도 비웁니다. 점심에 다녀올 수 있어요.",
            },
        ],
    }}}


class PersonalityRecommendationResponse(BaseModel):
    applicant_id: str
    personalityAnalysis: PersonalityAnalysisAI
    breedRecommendation: Dict[str, Any]
    sources_used: Dict[str, bool] = Field(default_factory=lambda: {
        "tests": True,
        "interview_history": False,
        "preference": False,
        "profile": False,
    })