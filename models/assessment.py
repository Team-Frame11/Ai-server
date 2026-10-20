from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

class AssessmentRecord(BaseModel):
    assessment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    # 통합 세션에서는 assessment_id == session_id로 운용한다.
    # 예전 assessment:{id} 데이터를 읽을 때를 위해 optional로 둔다.
    session_id: Optional[str] = None
    applicant_id: str
    # 문항 순서대로 정렬 + 역문항 반영된 원점수
    neo: List[int] = Field(default_factory=list)
    anger: List[int] = Field(default_factory=list)
    pclr: List[int] = Field(default_factory=list)
    # 검증된 PREF 답변 (품종 추천(/api/v1/ai/breeds/recommend)에 사용)
    preference: Dict[str, Any] = Field(default_factory=dict)
    # LLM이 문항 key를 그대로 볼 수 있도록 보관하는 원본 답안
    raw_answers: Dict[str, Any] = Field(default_factory=dict)
    # 최종 피드백의 보조 근거로 쓸 회원 상세 프로필 (없을 수 있음)
    profile: Optional[Dict[str, Any]] = None
    # AI 면접/최종 피드백 성격 분석 결과 (품종 추천에서 재사용)
    personality_analysis: Optional[Dict[str, Any]] = None
    # 최종 피드백 때 확인한 AI 면접 질문/답변 원문 (품종 추천에서 재사용)
    interview_turns: List[Dict[str, Any]] = Field(default_factory=list)
    # 최종 피드백 후에도 품종 추천 LLM이 볼 수 있는 NEO/ANGER/PCLR 원응답 스냅샷
    test_responses: Dict[str, List[int]] = Field(default_factory=dict)
