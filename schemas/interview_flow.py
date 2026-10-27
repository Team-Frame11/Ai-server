from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

# AI 면접은 총 4문항으로 진행한다.
TOTAL_INTERVIEW_QUESTIONS = 4


# 질문 생성 API 응답 (1~4번째 사이클).
# - 질문이 나온 경우: question/question_number/end=false
# - 4번째 질문: end=true
class InterviewFlowResponse(BaseModel):
    # 설문 제출 때 Redis에 만들어진 검사 ID. 이후 모든 면접 호출에 그대로 넘긴다.
    assessment_id: str = Field(
        ..., description="설문/면접을 묶는 assessment_id (Redis 키)",
        examples=["320b75fa-d43c-49ba-aa40-a12e63be80f8"],
    )
    # 면접 종료 여부. 4번째 질문과 함께 true로 내려간다.
    end: bool = Field(False, description="면접 종료 여부 (4번째 질문)")
    # 지원자에게 던질 질문
    question: Optional[str] = Field(
        None, description="지원자에게 던질 질문",
        examples=["반려동물이 있을 때 가장 걱정되는 부분은 무엇인가요?"],
    )
    # 이번 질문의 순번 (1~4)
    question_number: Optional[int] = Field(
        None, ge=1, le=TOTAL_INTERVIEW_QUESTIONS,
        description="이번 질문의 순번 (1~4)", examples=[1],
    )
    # 전체 질문 수 (4 고정)
    total_questions: int = Field(
        TOTAL_INTERVIEW_QUESTIONS, description="전체 질문 수", examples=[4]
    )
    # 지금까지 생성된 질문 수
    question_count: int = Field(
        0, ge=0, description="지금까지 생성된 질문 수", examples=[1]
    )

    model_config = {"json_schema_extra": {"examples": [
        {
            "assessment_id": "320b75fa-d43c-49ba-aa40-a12e63be80f8",
            "end": False,
            "question": "반려동물이 있을 때 가장 걱정되는 부분은 무엇인가요?",
            "question_number": 1,
            "total_questions": 4,
            "question_count": 1,
        },
        {
            "assessment_id": "320b75fa-d43c-49ba-aa40-a12e63be80f8",
            "end": True,
            "question": "마지막으로, 입양 후 첫 한 달 동안의 계획을 말씀해 주세요.",
            "question_number": 4,
            "total_questions": 4,
            "question_count": 4,
        },
    ]}}
