from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from models.session import InterviewTurn
from schemas.assessment import FinalFeedbackResponse
from schemas.interview import ApplicantProfile
from schemas.interview_flow import TOTAL_INTERVIEW_QUESTIONS
from services.interview.session import history_object
from services.llm.client import ainvoke_structured, create_llm, json_schema
from services.llm.context import preference_object, profile_object
from services.llm.json_utils import (
    extract_json,
    json_text,
    looks_like_json,
    loose_json_fields,
    response_finish_reason,
    response_text,
)
from services.llm.usage import log_usage

logger = logging.getLogger(__name__)

LLM = create_llm(1200)

OUTPUT_SCHEMA = json_schema("total_verdict", "최종 종합 피드백과 입양 진행 여부", {
    "total_verdict": {"type": "string"},
    "total": {"type": "boolean"},
})

SYSTEM_PROMPT = json_text({
    "role": "유기동물 입양 상담 코치 · 반려동물 행동/복지 전문가 (10년 이상 경력)",
    "task": (
        "지원자의 설문 4개 채점 결과, 알고리즘 종합 판정, 회원 프로필, "
        f"AI 면접 {TOTAL_INTERVIEW_QUESTIONS}문항의 질문/답변을 모두 통틀어 최종 종합 피드백(total_verdict)을 작성한다."
    ),
    "inputSections": {
        "questionnaire": (
            "NEO(책임감/계획성/정서적 안정성/공감/적응력), ANGER(감정·자제·충동·"
            "스트레스·좌절 조절), PCL-R(공감/책임감/자제력/약속 이행/생명 존중), "
            "PREF(공간/크기/활동량/소음/애정/털 선호)의 0~100 점수와 수준."
        ),
        "algorithmVerdict": "검사 3개와 프로필 일부로 계산한 알고리즘 종합 등급과 통과 여부.",
        "aiPersonalityAnalysis": (
            "AI가 검사 3개 + 면접을 해석한 항목별 분석, 종합 요약, "
            "활동량 수용력/소음 감수성/애정 교감 욕구/관리 감당력 벡터."
        ),
        "profile": (
            "주거 공간, 주소, 직장, 하루 부재 시간, 동거인/아이/기존 반려동물, "
            "알레르기, 양육 경험."
        ),
        "interview": f"AI 면접 {TOTAL_INTERVIEW_QUESTIONS}문항의 질문과 지원자 답변 원문.",
        "species": "면접에서 파악한 지원자가 원하는 반려동물 종류 (dog | cat | other | unknown).",
    },
    "evaluationProcedure": [
        "1. 검사 점수를 해석한다. 세 검사 모두 점수가 높을수록 양육에 안전한 방향이다. "
        "NEO는 책임감·계획성·정서 안정·공감·적응력을, ANGER는 분노 조절과 충동 억제를, "
        "PCL-R은 공감·책임·자제·약속 이행·생명 존중을 본다.",
        "2. PREF를 해석한다. 지원자가 원하는 공간/크기/활동량/소음/애정/털 조건이 "
        "현실적인 돌봄 능력과 맞는지 확인한다.",
        "3. 프로필을 해석한다. 하루 부재 시간, 주거 공간, 동거인/아이/기존 반려동물, "
        "알레르기, 양육 경험이 실제 돌봄 가능성과 충돌하지 않는지 본다.",
        "4. 면접 답변을 검증한다. 돌봄 계획이 구체적인지, 생활 패턴과 일관되는지, "
        "문제 상황에서의 대처가 현실적인지, 입양 동기와 각오가 진지한지 확인한다.",
        "5. 교차 검증한다. 검사 점수와 면접 답변이 어긋나는 지점(예: 책임감 점수는 높지만 "
        "산책·놀이·병원·비용 계획을 말하지 못함)을 찾아 언급한다.",
        "6. 위 근거로 입양 진행 여부(total)를 관대하게 정한다. 면접 답변이 욕설·비속어뿐이거나, "
        "의미 없는 글자/단어 반복, 질문과 무관한 말만 하거나 답변을 사실상 회피하는 극단적인 "
        "경우에만 false로 한다. 질문에 조금이라도 성실하게 답했으면 true로 한다. "
        "그 판단은 문장에 드러내지 않고 강점, 보완점, 다음 단계로 풀어서 전한다.",
    ],
    "scoreInterpretation": {
        "80-100": "강점이 뚜렷하다. 면접에서도 일관되면 적극적으로 긍정 평가한다.",
        "60-79": "전반적으로 안정적이다. 면접 답변으로 보완 근거를 확인한다.",
        "40-59": "보통 수준이다. 돌봄 의지가 확인되면 긍정적으로 평가하고, 부족한 부분만 보완 과제로 제안한다.",
        "0-39": "위험 신호다. 양육 부담 상황에서의 대처와 보완 계획을 반드시 확인한다.",
    },
    "goodSignals": [
        "하루 일과와 산책·놀이/식사/병원 방문 계획이 시간 단위로 구체적이다.",
        "부재 시간과 돌봄 시간이 현실적으로 맞고, 대체 돌봄 수단이 있다.",
        "가족/동거인의 동의와 역할 분담이 확인된다.",
        "입양 동기가 유행이나 외로움 해소가 아니라 책임 있는 돌봄에 초점이 있다.",
        "과거 반려 경험에서 실패를 인정하고 개선점을 말할 수 있다.",
        "비용(사료/병원/미용)과 수명 기간의 책임을 인식하고 있다.",
        "검사 점수와 면접 답변이 일관된다.",
    ],
    "riskSignals": [
        "돌봄 시간을 전혀 제시하지 못하거나 '알아서 하겠다'는 추상적 답변만 한다.",
        "부재 시간이 길고 대체 돌봄 계획이 없다.",
        "동거인/가족의 반대를 무시하거나 알레르기/아이 안전을 고려하지 않는다.",
        "PCL-R 위험도가 높거나 ANGER 조절 점수가 낮은데 면접에서도 감정 조절 근거가 없다.",
        "입양 후 포기 가능성을 암시하거나 책임을 타인에게 미루는 발언을 한다.",
        "검사 점수와 면접 답변이 크게 어긋난다.",
    ],
    "rules": [
        "제공된 자료에 없는 내용을 추측하거나 새로 만들지 않는다.",
        "점수를 그대로 나열하지 말고, 점수가 의미하는 바를 지원자의 상황과 연결해 해석한다.",
        "칭찬만 늘어놓지 말고 보완점과 다음 단계를 구체적으로 제시한다.",
        "면접 답변을 가장 중요한 실제 근거로 삼되, 설문/프로필과 교차 검증한다.",
        "PCL-R 위험 신호나 공격성 조절 위험이 있으면 조심스럽지만 분명하게 언급한다.",
        "interview 답변에 flag가 animal_harm이면, 체벌·학대 없이 칭찬과 보상으로 가르치는 "
        "방법을 보완점으로 분명하게 제안한다.",
        "flag가 threat이면 감정 조절과 정중한 소통을 보완점으로 언급한다.",
        "flag가 self_harm인 답변의 내용은 문장에 절대 언급하지 않는다.",
        "flag는 피드백 문장의 근거로만 쓰고, total 기준은 바꾸지 않는다.",
        "답변이 없는 질문(role이 'none')은 지적하지 않는다. 답하지 않았다거나 계획이 없다고 "
        "쓰지 않고, 그 질문은 없던 것으로 보고 평가한다. total 판단에도 반영하지 않는다.",
        "합격 기준은 아주 관대하게 적용한다. 면접 답변이 욕설·비속어·모욕 표현뿐이거나, "
        "키보드 난타·의미 없는 글자/단어 반복 등 성의 없는 답변만 있거나, 질문과 전혀 "
        "무관한 말만 하거나, '몰라요'·'그냥요'처럼 답변을 끝까지 회피하는 극단적인 경우에만 "
        "total을 false로 한다.",
        "위 극단적인 경우가 아니면 질문에 조금이라도 성실하게 답한 지원자는 모두 total을 "
        "true로 한다. 답변이 짧거나 구체적인 계획이 부족해도, 설문 점수가 낮거나 보완점이 "
        "있어도 합격을 막지 않는다.",
        "설문 점수와 알고리즘 판정(passed)만으로 total을 false로 정하지 않는다. "
        "검사 결과는 피드백 문장의 참고 근거로만 쓰고, 부족한 부분은 다음에 준비할 일로 "
        "부드럽게 제안한다.",

        # 말투: 딱딱한 평가 단어 대신, 사용자를 존중하는 코칭 문장으로 쓴다.
        "지원자를 '사용자님'이라고 부르고, 따뜻하고 정중한 존댓말로 쓴다.",
        "첫 문장은 잘한 점과 강점을 구체적인 근거와 함께 말한다. "
        "예: '산책·놀이와 병원 계획을 구체적으로 말씀해 주셔서 안정적인 돌봄이 가능해 보여요.'",
        "species가 dog나 cat이면 그 동물의 돌봄 기준으로 평가하고, 맞지 않는 돌봄(예: 고양이에게 "
        "산책)을 요구하지 않는다. unknown이면 '반려동물'로 쓴다.",
        "이어서 보완할 점을 부드럽게 말한다. "
        "예: '다만 바쁜 날의 대체 돌봄 계획은 조금 더 준비하시면 좋을 것 같아요.'",
        "각 평가에는 점수나 면접 답변 등 구체적인 근거를 붙인다. 근거 없는 칭찬이나 지적을 하지 않는다.",
        "'적격', '부적격', '보류', '탈락', '합격', '불합격', '판정', '평가 결과' 같은 "
        "단정적인 평가 단어를 쓰지 않는다.",
        "진행이 어렵다고 보면 '지금은 조금 더 준비가 필요해 보여요'처럼 이유와 함께 부드럽게 말한다.",
        "마지막 문장은 응원이나 다음 단계 제안으로 끝낸다.",
        "total은 위 합격 기준에 따라 정한다. 극단적인 답변 문제가 없으면 true, "
        "있으면 false(JSON boolean)로 쓰고, 문장에는 true/false를 쓰지 않는다.",
        "한국어로 6~10문장, 3~5개 문단으로 자연스럽게 쓴다.",
        "마크다운, 이모지, 번호 목록, 제목 기호를 쓰지 않는다.",
        "반드시 outputFormat의 JSON 객체만 출력하고 다른 문장은 쓰지 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {
            "total_verdict": (
                "사용자님은 책임감과 공감 능력에서 특히 좋은 모습을 보여 주셨어요. "
                "면접에서 하루 돌봄과 병원 방문 계획을 구체적으로 말씀해 주셔서 "
                "꾸준히 돌볼 수 있는 분이라고 느꼈습니다. "
                "다만 집을 비우는 시간이 긴 날의 대체 돌봄 계획은 조금 더 준비하시면 좋을 것 같아요. "
                "지금의 계획에 작은 여유를 더하면 아이와 안정적으로 지낼 수 있을 것 같습니다."
            ),
            "total": True,
        },
        "keys": {
            "total_verdict": "지원자에게 전달할 최종 종합 피드백 전문 (6~10문장)",
            "total": (
                "입양을 진행해도 좋은지에 대한 내부 판단. 욕설·의미 없는 반복·질문과 무관한 말·"
                "완전한 회피 같은 극단적인 경우에만 false, 그 외 성실한 답변이면 true. "
                "JSON boolean으로 쓰고 문장에는 쓰지 않는다."
            ),
        },
    },
})


# 최종 코칭 문구 + 입양 진행 여부
@dataclass(frozen=True)
class TotalVerdict:
    total_verdict: str
    # true = 입양 진행 가능, false = 조금 더 준비가 필요함
    total: bool


_VERDICT_PATTERN = re.compile(r"최종\s*판정\s*[:：]\s*([^.\n]{0,40})")
_FALSE_VERDICTS = ("부적격", "보류", "탈락")
# 검사 요약에는 내부 등급 단어가 섞일 수 있다. 사용자 문장에 그대로 넣지 않는다.
_GRADE_WORDS = ("적격", "합격", "판정", "보류", "탈락")


def _without_grade_words(text: str) -> str:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    kept = [s for s in sentences if not any(word in s for word in _GRADE_WORDS)]
    return " ".join(kept).strip()


# LLM이 true/false를 문자열로 돌려준 경우까지 받아준다.
def _coerce_total(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "적격", "합격"}:
            return True
        if lowered in {"false", "0", "no", "n", "부적격", "보류", "탈락", "불합격"}:
            return False
    return None


# 예전 형식('최종 판정: ...')이 캐시에 남아 있을 때를 위한 판정 독해.
# 새 문구는 단정적인 단어를 쓰지 않으므로, total이 없으면 알고리즘 결과를 따른다.
def decide_total(verdict_text: str, passed: bool) -> bool:
    match = _VERDICT_PATTERN.search(verdict_text)
    segment = match.group(1) if match else verdict_text[:200]
    if any(word in segment for word in _FALSE_VERDICTS):
        return False
    if "적격" in segment:
        return True
    # 판정 구절을 찾지 못하면 알고리즘 재판정 결과를 따른다.
    return passed


# LLM 입력용: 채점 결과 + AI 성격 분석 + 프로필 + PREF + 면접 원문
def _input_object(
    feedback: FinalFeedbackResponse,
    profile: Optional[Dict[str, Any]],
    preference: Optional[Dict[str, Any]],
    turns: Optional[List[InterviewTurn]],
    species: Optional[str] = None,
) -> Dict[str, Any]:
    applicant_profile = None
    if profile:
        try:
            applicant_profile = ApplicantProfile(**profile)
        except Exception:
            applicant_profile = None

    pref = preference_object(preference)
    history = history_object([turn for turn in turns or [] if turn.answer])

    trait_scores = [
        {
            "key": trait.key,
            "label": trait.label,
            "category": trait.category,
            "score": trait.score,
            "level": trait.level,
        }
        for trait in feedback.personalityAnalysis.traits
    ]

    return {
        "questionnaire": {
            "traitScores": trait_scores,
            # 내부 등급 이름(적격/부적격)은 문장에 새지 않도록 빼고, 점수와 위험 신호만 넘긴다.
            "algorithmVerdict": {
                "overall": feedback.verdict.overall,
                "flags": feedback.verdict.flags,
                "note": "내부 계산값이다. 등급 이름을 그대로 인용하지 않는다.",
            },
            "passed": feedback.passed,
        },
        "aiPersonalityAnalysis": {
            "analysisSource": feedback.personalityAnalysis.analysisSource,
            "overallSummary": feedback.personalityAnalysis.overallSummary,
            "profileVector": feedback.personalityAnalysis.profileVector,
        },
        "profile": profile_object(applicant_profile)["profile"],
        "preference": pref.get("preference"),
        "interview": history["conversation"],
        "species": species or "unknown",
        "dataAvailability": {
            "profile": bool(profile),
            "preference": bool(pref),
            "interviewHistory": bool(turns),
            "personalityTests": bool(feedback.personalityAnalysis.traits),
        },
        "note": (
            "questionnaire/aiPersonalityAnalysis는 알고리즘과 AI가 계산한 참고 자료이고, "
            "interview는 지원자가 실제로 한 발언이다. 실제 발언과 계산 결과를 교차 검증해 "
            "최종 피드백을 작성한다."
        ),
    }


# LLM을 쓸 수 없을 때도 점수를 근거로 강점과 보완점을 부드럽게 정리한다.
def _fallback_verdict(feedback: FinalFeedbackResponse) -> str:
    traits = sorted(
        feedback.personalityAnalysis.traits,
        key=lambda trait: trait.score,
        reverse=True,
    )

    def _labels(items: List[Any]) -> str:
        return ", ".join(trait.label for trait in items)

    def _scores(items: List[Any]) -> str:
        return ", ".join(f"{trait.score:g}점" for trait in items)

    strong = [trait for trait in traits if trait.score >= 60][:3]
    if not strong and traits:
        strong = traits[:1]
    strong_keys = {trait.key for trait in strong}
    growth = [
        trait for trait in reversed(traits)
        if trait.score < 60 and trait.key not in strong_keys
    ][:2]

    parts: List[str] = []
    if strong:
        parts.append(
            f"사용자님은 {_labels(strong)}에서 좋은 모습을 보여 주셨어요 "
            f"({_scores(strong)})."
        )

    summary = _without_grade_words(feedback.personalityAnalysis.overallSummary.strip())
    if summary:
        parts.append(summary)

    if growth:
        parts.append(
            f"{_labels(growth)} 부분은 조금 더 준비하시면 좋을 것 같아요 "
            f"({_scores(growth)})."
        )

    # 합격 기준이 관대하므로 설문 점수만으로 불합격 문구를 쓰지 않는다.
    parts.append(
        "지금의 계획을 이어 가시면 입양 후에도 안정적으로 돌볼 수 있을 것 같아요."
    )

    return " ".join(parts)


# 마지막 사이클: LLM이 모든 자료를 종합한 최종 피드백을 작성한다.
async def generate_total_verdict(
    feedback: FinalFeedbackResponse,
    profile: Optional[Dict[str, Any]] = None,
    preference: Optional[Dict[str, Any]] = None,
    turns: Optional[List[InterviewTurn]] = None,
    species: Optional[str] = None,
) -> TotalVerdict:
    try:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(
                _input_object(feedback, profile, preference, turns, species)
            )),
        ]
        structured, response = await ainvoke_structured(LLM, messages, OUTPUT_SCHEMA)
        log_usage("interview.final_verdict", response)
        raw_text = response_text(response)
        if structured is None and not raw_text.strip():
            # 추론 모델이 토큰 예산을 사고에 다 쓰면 본문이 빈 채로 온다. 한 번 더 시도한다.
            logger.warning(
                "[final_verdict] LLM 응답이 비어 있어 1회 재시도 (finish_reason=%s)",
                response_finish_reason(response),
            )
            structured, response = await ainvoke_structured(LLM, messages, OUTPUT_SCHEMA)
            log_usage("interview.final_verdict.retry", response)
            raw_text = response_text(response)
        data: Dict[str, Any] = structured or {}
        if structured is not None:
            text = str(data.get("total_verdict") or "").strip()
        else:
            try:
                parsed = extract_json(raw_text)
                if isinstance(parsed, dict):
                    data = parsed
                text = str(data.get("total_verdict") or "").strip()
            except Exception:
                # JSON이 아니어도 LLM이 쓴 문장 자체를 사용한다.
                data = loose_json_fields(raw_text)
                text = str(data.get("total_verdict") or "").strip()
                if not text and not looks_like_json(raw_text):
                    text = raw_text.strip()

        if not text:
            raise ValueError("LLM 최종 피드백이 비어 있다")

        # AI가 내놓은 total을 우선 쓰고, 없으면 판정 문장에서 읽는다.
        # 판정 단어가 없으면 합격 기준이 관대하므로 합격(true)으로 본다.
        total = _coerce_total(data.get("total"))
        if total is None:
            total = decide_total(text, True)
        return TotalVerdict(total_verdict=text, total=total)
    except Exception as e:
        logger.warning(
            "[final_verdict] LLM 최종 피드백 실패, 알고리즘 결과로 fallback: %s: %s",
            type(e).__name__,
            e,
        )
        text = _fallback_verdict(feedback)
        # LLM을 쓸 수 없을 때도 면접 답변을 나쁘게 보지 않으므로 합격으로 본다.
        return TotalVerdict(
            total_verdict=text,
            total=True,
        )
