from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# 면접의 1턴: 질문 / 대답 한 세트.
# answer가 None이면 아직 답변을 기다리는 질문임.
class InterviewTurn(BaseModel):
    question: str
    answer: Optional[str] = None
    # 이 질문이 다룬 확인 영역(INTERVIEW_AREAS 중 하나).
    # 질문 생성 시 "이미 다룬 영역"을 대화록 없이 판단하는 데 쓴다.
    area: Optional[str] = None
    # 욕설/무성의한 답변으로 같은 질문을 다시 물은 횟수.
    # 일정 횟수를 넘기면 답변을 그대로 기록하고 다음 질문으로 넘어간다.
    reask_count: int = 0
    flag: Optional[str] = None


# assessment_id 하나에 함께 저장되는 검사지 결과.
# NEO/ANGER/PCLR/PREF, 프로필, AI 최종 피드백, 면접 기록을 한 assessment에서 관리한다.
class SessionAssessment(BaseModel):
    # 문항 순서대로 정렬 + 역문항 반영된 원점수
    neo: List[int] = Field(default_factory=list)
    anger: List[int] = Field(default_factory=list)
    pclr: List[int] = Field(default_factory=list)

    # 검증된 PREF 답변 (품종 추천에 사용)
    preference: Dict[str, Any] = Field(default_factory=dict)

    # LLM이 문항 key를 그대로 볼 수 있도록 보관하는 원본 답안
    # 예: {"neo": {...}, "pref": {...}, "anger": {...}, "pclr": {...}}
    raw_answers: Dict[str, Any] = Field(default_factory=dict)

    # 최종 피드백의 보조 근거로 쓸 회원 상세 프로필
    profile: Optional[Dict[str, Any]] = None

    # AI 최종 피드백 성격 분석 결과 (품종 추천에서 재사용)
    personality_analysis: Optional[Dict[str, Any]] = None

    # 최종 피드백 후에도 품종 추천 LLM이 볼 수 있는 원응답 스냅샷
    test_responses: Dict[str, List[int]] = Field(default_factory=dict)

    # 한 번 소비된 검사/PREF를 표시한다.
    # 레코드 자체는 면접 기록 때문에 유지하고, get_assessment가
    # 소비 완료된 검사 결과를 없는 것처럼 보이게 한다.
    tests_consumed: bool = False
    preference_consumed: bool = False


# Redis에 TTL과 함께 임시 저장되는 검사 번들.
# assessment_id: 설문 + AI 면접 + 최종 결과 전체를 식별하는 유일한 키
class InterviewSession(BaseModel):
    assessment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    assessment: SessionAssessment = Field(default_factory=SessionAssessment)
    history: List[InterviewTurn] = Field(default_factory=list)
    species: Optional[str] = None
    # 9문항 면접이 끝난 뒤 만들어진 종합 피드백 + 품종 추천 결과.
    # 검사/PREF는 한 번 소비되므로, 재호출 시 같은 결과를 돌려주기 위해 보관한다.
    final_report: Optional[Dict[str, Any]] = None
