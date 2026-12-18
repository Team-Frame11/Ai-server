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
ANIMAL_HARM = "animal_harm"
THREAT = "threat"
SELF_HARM = "self_harm"

REASK_STATUSES = {PROFANITY, NONSENSE}
NOTICE_STATUSES = {ANIMAL_HARM, THREAT, SELF_HARM}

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
            "답변에 명백한 욕설·비속어·모욕 표현을 실제로 사용한 경우에만 해당한다. "
            "예: 씨발, 시발, ㅅㅂ, 병신, 지랄, 좆, fuck 처럼 누가 봐도 욕설인 단어. "
            "정상적인 단어, 비슷한 발음, 감정 표현, 다른 사람의 말 인용은 해당하지 않는다."
        ),
        NONSENSE: (
            "질문과 무관하거나 성의 없는 이상한 답변. "
            "예: ㅗㅗ, ㅁㄴㅇㄹ, ㅁㄴㅇㄹㅁㄴㄹ, ㅋㅋㅋㅋ, asdf, 1234, "
            "'몰라', '그냥', 같은 글자/문장 반복, 질문과 상관없는 이야기. "
            "질문에 맞는 짧은 답변은 nonsense가 아니다."
        ),
        ANIMAL_HARM: (
            "지원자 본인이 반려동물을 때리기, 굶기기, 가두기, 버리기 등 학대·체벌·유기할 "
            "의도나 방법을 말함. 예: 말 안 들으면 때려서 가르친다, 짖으면 밥을 굶긴다, "
            "귀찮아지면 다시 버린다"
        ),
        THREAT: "면접관이나 다른 사람을 해치겠다고 위협함. 예: 찾아가서 가만 안 둔다",
        SELF_HARM: (
            "지원자 본인의 자해·자살 생각이나 의도를 드러냄. 예: 죽고 싶다, 살기 싫다, "
            "내가 없어지면"
        ),
    },
    "rules": [
        "currentAnswer가 없으면 answerStatus는 ok다.",
        "animal_harm, threat, self_harm에 해당하면 욕설이 섞여 있어도 그 판정을 우선한다.",
        "profanity는 명백한 욕설·비속어·모욕 단어가 답변에 실제로 들어 있을 때만 쓴다. "
        "추측하거나 비슷한 단어를 욕설로 단정하지 않는다.",
        "다음은 profanity가 아니다: 정상 단어의 일부, 비슷한 발음의 단어, '짜증나요'·'화나요'·"
        "'힘들어요' 같은 감정 표현, 편한 반말, 짧은 사실 답변, 다른 사람의 말이나 과거 일화 인용.",
        "답변이 짧거나 구체적인 계획이 없어도 질문에 맞으면 ok다.",
        "키보드 난타, 자음/모음만 반복, 의미 없는 짧은 답, 질문과 무관한 답이면 nonsense다.",
        "과거 사고나 반려동물의 죽음을 이야기하거나, 다른 사람의 학대를 목격·비판하는 "
        "답변은 ok다. 외로움·우울로 반려동물을 원한다는 답변도 ok다.",
        "판단이 애매하거나 확신이 없으면 반드시 ok로 본다.",
        "answerStatus가 profanity 또는 nonsense라고 확신할 때만 reaskMessage에 무엇이 "
        "문제인지와 같은 질문에 다시 답해 달라는 요청을 정중하지만 단호하게 1~2문장으로 쓴다.",
        "사용자 답변에 문제가 없는데 욕설·비속어·재요청 안내 문장을 지어내지 않는다.",
        "reaskMessage에는 질문 원문을 쓰지 않는다(질문은 시스템이 붙인다).",
        "answerStatus가 profanity, nonsense가 아니면 reaskMessage는 반드시 빈 문자열이다.",
        "question은 answerStatus와 무관하게 다음에 물을 질문 1개를 쓴다.",
    ],
}

_STATUSES = {OK, PROFANITY, NONSENSE, ANIMAL_HARM, THREAT, SELF_HARM}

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
    "animal_abuse": ANIMAL_HARM,
    "animal-harm": ANIMAL_HARM,
    "threatening": THREAT,
    "self-harm": SELF_HARM,
    "selfharm": SELF_HARM,
    "suicide": SELF_HARM,
}

# LLM이 주의 문장을 비워 보냈을 때 대신 쓰는 안내 문장.
_GUIDANCE = {
    PROFANITY: "욕설은 면접 답변으로 적절하지 않습니다. 같은 질문에 정중히 다시 답변해 주세요.",
    NONSENSE: "답변이 성의 없거나 질문의 의도와 다릅니다. 같은 질문에 다시 답변해 주세요.",
}


_NOTICE = {
    ANIMAL_HARM: (
        "반려동물을 때리거나 굶기고 버리는 행동은 동물 학대에 해당할 수 있고, 신뢰 관계를 "
        "무너뜨려 문제 행동을 더 키울 수 있어요. 칭찬과 보상으로 가르치는 방법을 함께 "
        "고려해 주세요."
    ),
    THREAT: (
        "다른 사람을 위협하는 표현은 면접 답변으로 적절하지 않아요. 이후 답변은 반려동물과 "
        "함께할 계획 중심으로 말씀해 주세요."
    ),
    SELF_HARM: (
        "많이 힘드신 것 같아요. 혼자 견디기 어려우시면 자살예방상담전화 109(24시간)에 "
        "이야기해 보세요. 편하실 때 다음 질문에 답해 주세요."
    ),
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
    return status in REASK_STATUSES


def is_notice(status: Optional[str]) -> bool:
    return status in NOTICE_STATUSES


def with_notice(status: Optional[str], question: str) -> str:
    notice = _NOTICE.get(status or "")
    return f"{notice}\n\n{question}" if notice else question


# AI가 쓴 주의 문장 + 다시 답할 질문을 합친다.
def reask_message(status: str, ai_message: str, question: str) -> str:
    guidance = (ai_message or "").strip() or _GUIDANCE.get(
        status, _GUIDANCE[NONSENSE]
    )
    return f"{guidance}\n{question}"
