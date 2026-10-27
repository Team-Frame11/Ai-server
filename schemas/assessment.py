from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from models.session import InterviewTurn
from schemas.frontend import FrontendRequestModel
from schemas.interview import ApplicantProfile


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
    # 반려동물 궁합용 성격 벡터 (0~100)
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


# 종합 판정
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


# 최종 피드백 요청: assessment_id로 검사지 + AI 면접 기록을 한 번에 조회한다.
# (내부 서비스용 입력 모델 - 최종 결과 API는 /api/v1/ai/interview/result)
class FinalFeedbackRequest(FrontendRequestModel):
    # 검사지 + AI 면접이 묶여 있는 검사 ID
    assessment_id: str = Field(..., description="설문 제출로 발급된 assessment_id")
    # AI 면접 기록: Redis에 없을 때 프론트가 들고 있는 질문/답변 목록
    previous_turns: Optional[List[InterviewTurn]] = None
    # AI 성격 분석에 함께 쓸 회원 상세 프로필 (없으면 제출 때 저장된 값 사용)
    profile: Optional[ApplicantProfile] = None

    model_config = {"json_schema_extra": {"example": {
        "assessment_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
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


# 최종 피드백 응답: 저장된 3개 검사(NEO/ANGER/PCLR)로 만든 AI 성격 분석 + 알고리즘 판정
class FinalFeedbackResponse(BaseModel):
    assessment_id: str
    personalityAnalysis: PersonalityAnalysisAI
    verdict: VerdictItem
    # 최종 재통과 여부 (알고리즘 재판정). false면 프론트는 품종 추천 화면으로 넘어갈 수 없다.
    passed: bool = Field(
        ..., description="최종 재통과 여부 (true/false)", examples=[True]
    )
    # 어떤 자료가 실제로 분석에 들어갔는지
    sources_used: Dict[str, bool] = Field(default_factory=lambda: {
        "tests": True,
        "interview_history": False,
        "profile": False,
    })
