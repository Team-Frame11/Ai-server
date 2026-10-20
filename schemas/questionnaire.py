from typing import Any, Dict, Optional

from pydantic import AliasChoices, BaseModel, Field, model_validator

from schemas.frontend import FrontendRequestModel
from schemas.interview import ApplicantProfile


# PREF 검사 6문항 답변
class PreferenceAnswers(FrontendRequestModel):
    sheddingTolerance: int = Field(..., ge=1, le=5, description="Q1 털 빠짐 감수도 (1~5)")
    activityPreference: int = Field(..., ge=1, le=5, description="Q2 원하는 활동량 (1~5)")
    noiseSensitivity: int = Field(..., ge=1, le=5, description="Q3 소리/울음 민감도 (1~5)")
    affectionStyle: str = Field(..., description="Q4 애정표현 선호: skinship | moderate | independent")
    livingSpace: str = Field(..., description="Q5 생활 공간: narrow | medium | large")
    preferredSize: str = Field(..., description="Q6 선호 크기: small | medium | large | any")


# 검사 제출/간단 채점 요청
# 프론트엔드 계약은 flat 형식: {"neo": {...}, "pref": {...}, "anger": {...}, "pclr": {...}}
# 기존 {"answers": {...}} 형식과 "preference" 키도 계속 받아들인다.
class QuestionnaireComputedRequest(FrontendRequestModel):
    # 프론트 flat 형식에는 없을 수 있음 (없으면 Redis 저장 시 "unknown")
    applicant_id: str | None = None
    # 먼저 발급받은 통합 세션 ID. 있으면 이 세션에 검사 결과를 합쳐 저장한다.
    session_id: Optional[str] = None
    # 4개 검사지 답안을 한 번에 받아 채점 (검사 순서: NEO → PREF → ANGER → PCLR)
    neo: Dict[str, int] = Field(default_factory=dict)
    # PREF 선택 3문항(affectionStyle/livingSpace/preferredSize)은 1번부터의 옵션 번호도 허용
    pref: Dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("pref", "preference"),
    )
    anger: Dict[str, int] = Field(default_factory=dict)
    pclr: Dict[str, int] = Field(default_factory=dict)
    # AI 최종 피드백에 쓸 회원 상세 프로필
    profile: ApplicantProfile | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_nested_answers(cls, data: Any) -> Any:
        # 하위 호환: {"answers": {"neo": ..., "preference": ...}} 형식을 flat으로 펼친다
        if not isinstance(data, dict) or "answers" not in data:
            return data
        flat = dict(data)
        answers = flat.pop("answers")
        if isinstance(answers, dict):
            for key, value in answers.items():
                flat.setdefault(key, value)
        return flat

    model_config = {"json_schema_extra": {"example": {
        "neo": {"responsibility": 5, "planning": 4, "emotionalStability": 3, "empathy": 4, "adaptability": 3},
        "pref": {
            "sheddingTolerance": 5,
            "activityPreference": 3,
            "noiseSensitivity": 4,
            "affectionStyle": 1,
            "livingSpace": 2,
            "preferredSize": 4,
        },
        "anger": {"emotionControl": 4, "selfControl": 3, "impulseControl": 3, "stressManagement": 3, "frustrationTolerance": 4},
        "pclr": {"empathy": 2, "responsibility": 2, "selfControl": 1, "commitment": 2, "respectForLife": 2},
    }}}


# 프론트엔드용 간단 채점 결과 (네 검사 모두 값이 높을수록 좋음)
class AdoptionScoreSummary(BaseModel):
    # NEO-PI 백분율 0~100 (책임감·계획성 등 양육 역량, 높을수록 좋음)
    neo: int
    # 공격성 백분율 0~100 (높을수록 공격성 낮음)
    anger: int
    # PCL-R 백분율 0~100 (높을수록 안전)
    pclr: int
    # PREF 선호 적합도 0~100 (가장 잘 맞는 견종의 matchScore)
    pref: int
    # 입양 가능 여부 (NEO/ANGER/PCLR 종합 판정에서 부적격이면 false)
    total: bool


# 간단 채점 응답: 점수 요약 + 이후 서버 요청(품종 추천/최종 피드백)에 쓸 ID
class AdoptionScoreResponse(AdoptionScoreSummary):
    # 이제 검사지와 AI 면접이 같은 session_id를 사용한다.
    session_id: str = Field(..., description="이후 검사지/면접/추천 요청에 사용할 통합 세션 ID")
    assessment_id: str = Field(..., description="이후 요청에 사용할 검사 결과 키 (session_id와 동일)")

    model_config = {"json_schema_extra": {"example": {
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "assessment_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "neo": 76,
        "anger": 85,
        "pclr": 90,
        "pref": 93,
        "total": True,
    }}}


# 검사 제출 응답: 채점 결과 + AI 최종 피드백/추천에 다시 쓸 ID를 돌려줌
class QuestionnaireComputedResponse(BaseModel):
    applicant_id: str
    # 통합 세션 키. AI 면접/최종 피드백/품종 추천에 그대로 넘김
    session_id: str
    # 저장된 검사 결과 키. 새 흐름에서는 session_id와 같은 값이다.
    assessment_id: str
    # 알고리즘이 계산한 검사별 점수/해석 (neoPi / angerControl / responsibilityEmpathy)
    personalityAnalysis: Dict[str, Dict[str, object]]
    # 알고리즘이 계산한 입양 적합성 판정
    verdict: Dict[str, object]
    # 프론트엔드 계약용 간단 점수 {"neo", "anger", "pclr", "pref", "total"}
    scoreSummary: AdoptionScoreSummary
    # 검증된 PREF 답변 (품종 추천 요청에 그대로 사용)
    preference: Dict[str, Any]
    raw_ordered_scores: Dict[str, Any]
