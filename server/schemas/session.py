from __future__ import annotations

import uuid
from typing import List, Optional

from pydantic import BaseModel, Field

# Redis에 잠깐 저장하는 면접 세션
class InterviewSession(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    history: List["InterviewTurn"] = Field(default_factory=list)


# 면접의 턴: 질문 / 대답 한 세트
class InterviewTurn(BaseModel):
    question: str
    answer: Optional[str] = None