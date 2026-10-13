from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from schemas.frontend import FrontendRequestModel

# 저장할 대화 1개 (role: "ai"면 질문, "user"면 답변)
class ConversationMessage(FrontendRequestModel):
    role: str = Field(..., description='발화 주체: "ai"(질문) 또는 "user"(답변)', examples=["ai"])
    message: str = Field(..., description="발화 내용", examples=["첫 번째 질문입니다."])

    model_config = {"json_schema_extra": {"example": {
        "role": "user",
        "message": "아침 저녁으로 하루 두 번 산책시킬 계획입니다.",
    }}}


# Redis 저장 요청: session_id + role/message 목록
class SessionSaveRequest(FrontendRequestModel):
    # 없으면 서버가 새로 발급해서 응답으로 돌려줌
    session_id: Optional[str] = None
    # Redis에 append할 대화 목록 (role: "ai"/"user", message: 텍스트)
    messages: List[ConversationMessage] = Field(default_factory=list)

    model_config = {"json_schema_extra": {"example": {
        "session_id": "3f9c2a1e-5b7d-4c8e-9a2f-1d3e5f7a9b1c",
        "messages": [
            {"role": "ai", "message": "반려동물과 함께 지내면 하루 일과가 어떻게 달라질 것 같으세요?"},
            {"role": "user", "message": "아침에 산책시키고, 퇴근 후에 저녁 산책을 할 계획입니다."},
        ],
    }}}


# Redis 저장 응답
class SessionSaveResponse(BaseModel):
    session_id: str = Field(..., description="저장된(또는 새로 발급된) 세션 ID")
    # 현재까지 저장된 턴(질문/답변 세트) 수
    turn_count: int
    saved_message_count: int = Field(..., description="이번 요청에서 새로 저장된 message 개수")
    notes: Optional[str] = None
