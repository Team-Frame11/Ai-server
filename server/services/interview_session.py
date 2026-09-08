from __future__ import annotations

from typing import Any, Dict, List, Optional

from server.schemas.interview import InterviewTurn

# 인메모리 세션 방식
_session_store: Dict[str, Dict[str, Any]] = {}

# 지원자의 세션을 가져옴
def get_session(applicant_id: str) -> Dict[str, Any]:
    if applicant_id not in _session_store:
        _session_store[applicant_id] = {
            "turns": [],
            "created_at": "session_start",
        }
    return _session_store[applicant_id]

# 지원자 세션의 기록 목록 끝에 질문/답변 1턴을 추가
def append_turn(applicant_id: str, turn: InterviewTurn) -> Dict[str, Any]:
    session = get_session(applicant_id)
    session["turns"].append(turn)
    return session

# 지원자의 전체 질문 질문/답변 기록 가져옴
def get_turns(applicant_id: str) -> List[InterviewTurn]:
    session = get_session(applicant_id)
    return session.get("turns", [])

# LLM 프롬프트에 넣기 위한 요약 작업
def summary_for_prompt(applicant_id: str, max_turns: int = 12) -> str:
    turns = get_turns(applicant_id)[-max_turns:]
    if not turns:
        return "아직 이전 질문이 없습니다."

    lines: List[str] = []
    for i, turn in enumerate(turns, start=1):
        question = turn.question
        answer = turn.answer or "답변 없음"
        lines.append(f"[Q{i}] {question}\n[A{i}] {answer}")
    return "\n\n".join(lines)

# 지원자의 세션 삭제
def clear_session(applicant_id: str) -> None:
    _session_store.pop(applicant_id, None)

# 세션 상태 요약
def session_info(applicant_id: str) -> Dict[str, Any]:
    session = get_session(applicant_id)
    turns = session.get("turns", [])
    return {
        "applicant_id": applicant_id,
        "turn_count": len(turns),
        "created_at": session.get("created_at"),
        "recent_turns": turns[-6:],          # 확인용으로 최근 6턴만 담는다
    }

# 지원자 턴 진행 수 반환
def get_turn_count(applicant_id: str) -> int:
    session = get_session(applicant_id)
    return len(session.get("turns", []))

# 최종 피드백 요약 용: 전체 질문/답 반환
def build_full_history(applicant_id: str) -> List[InterviewTurn]:
    session = get_session(applicant_id)
    return list(session.get("turns", []))

# 지원자별 면접 맥락 / 상태 전부 삭제(finalize 이후 호출)
def wipe_session(applicant_id: str) -> None:
    _session_store.pop(applicant_id, None)