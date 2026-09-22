from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from server.schemas.assessment import PersonalityAnalysisAI
from server.schemas.interview import ApplicantProfile
from server.schemas.session import InterviewTurn


# 프론트엔드가 한 번에 보내는 4개 검사지(NEO/PREF/ANGER/PCLR) 답안.
class QuestionnaireAnswers(BaseModel):
    neo: Dict[str, int] = Field(default_factory=dict)
    preference: Dict[str, Any] = Field(default_factory=dict)
    anger: Dict[str, int] = Field(default_factory=dict)
    pclr: Dict[str, int] = Field(default_factory=dict)


class QuestionnaireComputedRequest(BaseModel):
    applicant_id: str
    # 4개 검사지 답안을 한 번에 받아 채점 (검사 순서: NEO → PREF → ANGER → PCLR)
    answers: QuestionnaireAnswers
    # 성격 도출에 함께 쓸 AI 면접 기록(선택). session_id(Redis) 또는 previous_turns.
    session_id: Optional[str] = None
    previous_turns: Optional[List[InterviewTurn]] = None
    # AI 성격 분석에 함께 쓸 회원 상세 프로필
    profile: Optional[ApplicantProfile] = None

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


class QuestionnaireComputedResponse(BaseModel):
    applicant_id: str
    # 알고리즘이 계산한 검사별 점수/해석 (neoPi / angerControl / responsibilityEmpathy)
    personalityAnalysis: Dict[str, Dict[str, object]]
    # PREF·회원정보를 제외하고, 3개 검사 + AI 면접으로 도출한 AI 성격 분석
    personalityAnalysisAI: PersonalityAnalysisAI
    # 알고리즘이 계산한 입양 적합성 판정
    verdict: Dict[str, object]
    # 도출한 성격(+PREF 선호) 기반 견종 추천
    breedRecommendation: Dict[str, Any]
    raw_ordered_scores: Dict[str, Any]
    # 어떤 자료가 실제로 분석/추천에 들어갔는지
    sources_used: Dict[str, bool] = Field(default_factory=lambda: {
        "tests": True,
        "interview_history": False,
        "preference": False,
        "profile": False,
    })


class PreferenceRecommendationRequest(BaseModel):
    applicant_id: str
    preference: Dict[str, Any]

    model_config = {"json_schema_extra": {"example": {
        "applicant_id": "user-1",
        "preference": {
            "sheddingTolerance": 4,
            "activityPreference": 3,
            "noiseSensitivity": 2,
            "affectionStyle": "skinship",
            "livingSpace": "medium",
            "preferredSize": "any",
        },
    }}}


class PreferenceRecommendationResponse(BaseModel):
    applicant_id: str
    preferenceMatching: Dict[str, Any]
