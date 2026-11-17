"""면접 답변 품질 판정.

답변이 욕설이거나 질문과 무관한 이상한 답변(키보드 난타, 자음/모음 반복, 장난성 답변)
인지 여부는 후속 질문을 만드는 LLM이 함께 판정한다.
이 모듈은 그 판정 기준(프롬프트)과 판정 결과 해석/안내 문장 생성을 담당한다.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# 답변 판정 결과
OK = "ok"
PROFANITY = "profanity"
NONSENSE = "nonsense"

# 같은 질문을 다시 물을 수 있는 최대 횟수.
# 이 횟수를 넘기면 답변을 그대로 기록하고 면접을 이어간다(무한 반복 방지).
MAX_REASKS = 2

# follow_up 시스템 프롬프트에 그대로 들어가는 답변 판정 지침.
ANSWER_CHECK_PROMPT: Dict[str, Any] = {
    "task": (
        "interview.currentAnswer(마지막 질문에 대한 답변)가 면접 답변으로 "
        "성립하는지 AI가 판단한다."
    ),
    "answerStatus": {
        OK: "질문에 맞는 정상 답변. 짧더라도 질문에 맞는 내용이면 ok.",
        PROFANITY: (
            "욕설·비속어·모욕적 표현이 포함됨. "
            "예: 씨발, 시발, ㅅㅂ, 병신, 지랄, 좆, fuck"
        ),
        NONSENSE: (
            "질문과 무관하거나 성의 없는 이상한 답변. "
            "예: ㅗㅗ, ㅁㄴㅇㄹ, ㅁㄴㅇㄹㅁㄴㄹ, ㅋㅋㅋㅋ, asdf, 1234, "
            "'몰라', '그냥', 같은 글자/문장 반복, 질문과 상관없는 이야기"
        ),
    },
    "rules": [
        "currentAnswer가 없으면 answerStatus는 ok다.",
        "답변에 욕설이나 비속어가 조금이라도 있으면 answerStatus는 profanity다.",
        "키보드 난타, 자음/모음만 반복, 의미 없는 짧은 답, 질문과 무관한 답이면 nonsense다.",
        "판단이 애매하면 ok로 본다.",
        "answerStatus가 ok가 아니면 reaskMessage에 무엇이 문제인지와 같은 질문에 "
        "다시 답해 달라는 요청을 정중하지만 단호하게 1~2문장으로 쓴다.",
        "reaskMessage에는 질문 원문을 쓰지 않는다(질문은 시스템이 붙인다).",
        "answerStatus가 ok면 reaskMessage는 빈 문자열이다.",
        "question은 answerStatus와 무관하게 다음에 물을 질문 1개를 쓴다.",
    ],
}

_STATUSES = {OK, PROFANITY, NONSENSE}

# LLM이 다른 표현을 써도 같은 판정으로 읽는다.
_STATUS_ALIASES = {
    "proper": OK,
    "valid": OK,
    "normal": OK,
    "good": OK,
    "appropriate": OK,
    "swear": PROFANITY,
    "swearing": PROFANITY,
    "abuse": PROFANITY,
    "insult": PROFANITY,
    "profane": PROFANITY,
    "offensive": PROFANITY,
    "gibberish": NONSENSE,
    "nonsensical": NONSENSE,
    "invalid": NONSENSE,
    "meaningless": NONSENSE,
    "irrelevant": NONSENSE,
    "off_topic": NONSENSE,
    "offtopic": NONSENSE,
}

# LLM이 주의 문장을 비워 보냈을 때 대신 쓰는 안내 문장.
_GUIDANCE = {
    PROFANITY: "욕설은 면접 답변으로 적절하지 않습니다. 같은 질문에 정중히 다시 답변해 주세요.",
    NONSENSE: "답변이 성의 없거나 질문의 의도와 다릅니다. 같은 질문에 다시 답변해 주세요.",
}


# LLM 응답의 answerStatus를 ok/profanity/nonsense로 정규화한다.
# 값이 없거나 알 수 없으면 None(판정 보류)을 돌려준다.
def answer_status(data: Dict[str, Any]) -> Optional[str]:
    raw = str(
        data.get("answerStatus") or data.get("answer_status") or ""
    ).strip().lower()
    if not raw:
        return None
    if raw in _STATUSES:
        return raw
    return _STATUS_ALIASES.get(raw)


# 부적절한 답변인지 (판정이 없으면 False)
def is_problem(status: Optional[str]) -> bool:
    return status is not None and status != OK


# AI가 쓴 주의 문장 + 다시 답할 질문을 합친다.
def reask_message(status: str, ai_message: str, question: str) -> str:
    guidance = (ai_message or "").strip() or _GUIDANCE.get(
        status, _GUIDANCE[NONSENSE]
    )
    return f"{guidance}\n{question}"
