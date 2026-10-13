from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

class AssessmentRecord(BaseModel):
    assessment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    applicant_id: str
    # 문항 순서대로 정렬 + 역문항 반영된 원점수
    neo: List[int] = Field(default_factory=list)
    anger: List[int] = Field(default_factory=list)
    pclr: List[int] = Field(default_factory=list)
    # 검증된 PREF 답변 (품종 추천(/api/v1/breeds/recommend)에 사용)
    preference: Dict[str, Any] = Field(default_factory=dict)
    # 최종 피드백의 보조 근거로 쓸 회원 상세 프로필 (없을 수 있음)
    profile: Optional[Dict[str, Any]] = None
