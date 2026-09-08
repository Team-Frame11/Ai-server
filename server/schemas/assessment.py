from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# 성격 검사를 API로 보내는 요청 데이터
class PersonalityTestRequest(BaseModel):
    neo: List[int] = Field(..., min_length=5, max_length=5)     # 1~5
    disc: List[int] = Field(..., min_length=5, max_length=5)    # 1~5 (SD 포함)
    anger: List[int] = Field(..., min_length=5, max_length=5)   # 1~4
    pclr: List[int] = Field(..., min_length=5, max_length=5)    # 0~2

# 검사 1개 당 응답들
class ScoreItem(BaseModel):
    scores: Dict[str, float]
    analysis: str
    type: Optional[str] = None
    recommendation: Optional[str] = None

# 종합 결과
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
    personalityAnalysis: Dict[str, ScoreItem]
    verdict: VerdictItem
    raw_request: Optional[Dict[str, Any]] = None