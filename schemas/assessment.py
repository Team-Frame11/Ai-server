from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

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


# 최종 피드백 요청: 통합 session_id를 우선 사용하고,
# 예전 클라이언트를 위해 assessment_id도 계속 받는다.
class FinalFeedbackRequest(FrontendRequestModel):
    # 통합 세션 키. 검사지 + AI 면접 기록을 한 번에 조회한다.
    session_id: Optional[str] = None
    # 하위 호환: 새 흐름에서는 assessment_id == session_id
    assessment_id: Optional[str] = None
    # session_id/assessment_id가 없을 때 applicant_id의 진행 중 세션을 찾는다.
    applicant_id: Optional[str] = None
    # AI 면접 기록: session_id(Redis) 또는 previous_turns 중 하나로 넘긴다.
    previous_turns: Optional[List[InterviewTurn]] = None
    # AI 성격 분석에 함께 쓸 회원 상세 프로필 (없으면 제출 때 저장된 값 사용)
    profile: Optional[ApplicantProfile] = None

    @model_validator(mode="after")
    def _require_identifier(self):
        if not (self.session_id or self.assessment_id or self.applicant_id):
            raise ValueError("session_id, assessment_id, applicant_id 중 하나는 필요합니다.")
        return self

    model_config = {"json_schema_extra": {"example": {
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "assessment_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "applicant_id": "user-1",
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
    applicant_id: str
    # 통합 세션 키와 (하위 호환용) 검사 결과 키
    session_id: str
    assessment_id: str
    personalityAnalysis: PersonalityAnalysisAI
    verdict: VerdictItem
    # 어떤 자료가 실제로 분석에 들어갔는지
    sources_used: Dict[str, bool] = Field(default_factory=lambda: {
        "tests": True,
        "interview_history": False,
        "profile": False,
    })
