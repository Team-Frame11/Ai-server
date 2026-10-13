from typing import Any, Dict, List

from pydantic import BaseModel, Field

from schemas.frontend import FrontendRequestModel
from schemas.interview import ApplicantProfile


# 프론트엔드가 한 번에 보내는 4개 검사지 답안.
class QuestionnaireAnswers(FrontendRequestModel):
    neo: Dict[str, int] = Field(default_factory=dict)
    preference: Dict[str, Any] = Field(default_factory=dict)
    anger: Dict[str, int] = Field(default_factory=dict)
    pclr: Dict[str, int] = Field(default_factory=dict)


# PREF 검사 6문항 답변
class PreferenceAnswers(FrontendRequestModel):
    sheddingTolerance: int = Field(..., ge=1, le=5, description="Q1 털 빠짐 감수도 (1~5)")
    activityPreference: int = Field(..., ge=1, le=5, description="Q2 원하는 활동량 (1~5)")
    noiseSensitivity: int = Field(..., ge=1, le=5, description="Q3 소리/울음 민감도 (1~5)")
    affectionStyle: str = Field(..., description="Q4 애정표현 선호: skinship | moderate | independent")
    livingSpace: str = Field(..., description="Q5 생활 공간: narrow | medium | large")
    preferredSize: str = Field(..., description="Q6 선호 크기: small | medium | large | any")


# 검사 제출 요청
class QuestionnaireComputedRequest(FrontendRequestModel):
    applicant_id: str
    # 4개 검사지 답안을 한 번에 받아 채점 (검사 순서: NEO → PREF → ANGER → PCLR)
    answers: QuestionnaireAnswers
    # AI 최종 피드백에 쓸 회원 상세 프로필
    profile: ApplicantProfile | None = None

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "answers": {
            "neo": {"responsibility": 4, "planning": 3, "emotionalStability": 5, "empathy": 4, "adaptability": 3},
            "preference": {
                "sheddingTolerance": 4,
                "activityPreference": 3,
                "noiseSensitivity": 2,
                "affectionStyle": "skinship",
                "livingSpace": "medium",
                "preferredSize": "any",
            },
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


# 검사 제출 응답: 채점 결과 + AI 최종 피드백/추천에 다시 쓸 assessment_id를 돌려줌
class QuestionnaireComputedResponse(BaseModel):
    applicant_id: str
    # 저장된 검사 결과 키. AI 최종 피드백(/test-result) 요청에 그대로 넘김
    assessment_id: str
    # 알고리즘이 계산한 검사별 점수/해석 (neoPi / angerControl / responsibilityEmpathy)
    personalityAnalysis: Dict[str, Dict[str, object]]
    # 알고리즘이 계산한 입양 적합성 판정
    verdict: Dict[str, object]
    # 검증된 PREF 답변 (품종 추천 요청에 그대로 사용)
    preference: Dict[str, Any]
    raw_ordered_scores: Dict[str, Any]


# 검사 문항 1개 (key + 문항 텍스트)
class QuestionnaireItemsItem(BaseModel):
    key: str
    text: str


# 검사 문항 목록 응답 (문항 + 진행 순서 + 스케일 + 역문항)
class QuestionnaireItemsResponse(BaseModel):
    tests: Dict[str, List[QuestionnaireItemsItem]]
    # 검사 진행 순서: 프론트는 이 순서대로 NEO-PI → PREF → ANGER → PCLR 화면을 이어 보여줌
    test_order: List[str]
    scales: Dict[str, int]
    reverse_items: Dict[str, List[str]]
