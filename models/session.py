from __future__ import annotations

import uuid
from typing import List, Optional

from pydantic import BaseModel, Field

# 면접의 1턴: 질문 / 대답 한 세트.
# answer가 None이면 아직 답변을 기다리는 질문임.
class InterviewTurn(BaseModel):
    question: str
    answer: Optional[str] = None


# Redis에 TTL과 함께 임시 저장되는 면접 세션 엔티티.
class InterviewSession(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    history: List[InterviewTurn] = Field(default_factory=list)
