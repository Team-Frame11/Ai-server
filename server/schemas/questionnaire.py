from typing import Dict, List

from pydantic import BaseModel, Field

# 검사별 문항 답변 모음
class QuestionnaireAnswers(BaseModel):
    neo: Dict[str, int] = Field(default_factory=dict)
    disc: Dict[str, int] = Field(default_factory=dict)
    anger: Dict[str, int] = Field(default_factory=dict)
    pclr: Dict[str, int] = Field(default_factory=dict)

# 설문 계산 API로 보내는 값들
class QuestionnaireComputedRequest(BaseModel):
    applicant_id: str
    answers: QuestionnaireAnswers

# 설문 계산 API가 돌려주는 응답 데이터
class QuestionnaireComputedResponse(BaseModel):
    applicant_id: str
    personalityAnalysis: Dict[str, Dict[str, object]]
    verdict: Dict[str, object]
    raw_ordered_scores: Dict[str, List[int]]