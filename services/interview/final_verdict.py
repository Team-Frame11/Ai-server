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
from services.llm.client import create_llm
from services.llm.context import preference_object, profile_object
from services.llm.json_utils import (
    extract_json,
    json_text,
    response_finish_reason,
    response_text,
)
from services.llm.usage import log_usage

logger = logging.getLogger(__name__)

LLM = create_llm(1200)

SYSTEM_PROMPT = json_text({
    "role": "유기견 입양 심사위원장 · 반려동물 행동/복지 전문가 (10년 이상 경력)",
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
        "산책·병원·비용 계획을 전혀 말하지 못함)을 반드시 찾아 언급한다.",
        "6. 위 근거를 종합해 '적격/조건부 적격/보류/부적격' 중 하나를 분명히 정하고, "
        "그 이유와 다음 단계를 제시한다.",
    ],
    "scoreInterpretation": {
        "80-100": "강점이 뚜렷하다. 면접에서도 일관되면 적극적으로 긍정 평가한다.",
        "60-79": "전반적으로 안정적이다. 면접 답변으로 보완 근거를 확인한다.",
        "40-59": "보통 수준이다. 기본적인 돌봄 의지가 확인되면 '적격'으로 판정하고, 부족한 부분만 보완 과제로 제안한다.",
        "0-39": "위험 신호다. 양육 부담 상황에서의 대처와 보완 계획을 반드시 확인한다.",
    },
    "goodSignals": [
        "하루 일과와 산책/식사/병원 방문 계획이 시간 단위로 구체적이다.",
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
        "완벽한 계획을 요구하지 않는다. 설문 평균이 50점 이상(보통 수준)이고 "
        "명백한 위험 신호가 없으면 '적격'으로 판정한다.",
        "기본적인 돌봄 의지와 현실적인 계획만 확인되면 '적격'으로 판정하고, "
        "부족한 부분은 보완 과제로 제안한다.",
        "답변 누락이나 경험 부족만으로 보류/부적격을 주지 않는다. 부족한 점은 보완 과제로 안내한다.",
        "최종 결정은 첫 문장에 '최종 판정: 적격', '최종 판정: 조건부 적격', "
        "'최종 판정: 보류', '최종 판정: 부적격' 중 하나의 형식으로 분명히 쓴다.",
        "total은 최종 판정과 반드시 일치시킨다. 적격/조건부 적격이면 true, "
        "보류/부적격이면 false(JSON boolean)로 쓴다.",
        "한국어로 6~10문장, 3~5개 문단으로 자연스럽게 쓴다.",
        "마크다운, 이모지, 번호 목록, 제목 기호를 쓰지 않는다.",
        "반드시 outputFormat의 JSON 객체만 출력하고 다른 문장은 쓰지 않는다.",
    ],
    "outputFormat": {
        "type": "json",
        "example": {
            "total_verdict": (
                "최종 판정: 적격. 설문과 면접을 종합하면 돌봄 계획이 구체적이고 "
                "책임감이 높아 입양 적격으로 판단됩니다. 다만 초기 한 달은 산책 "
                "시간을 조금 더 확보하는 것이 좋습니다."
            ),
            "total": True,
        },
        "keys": {
            "total_verdict": "지원자에게 전달할 최종 종합 피드백 전문 (6~10문장)",
            "total": (
                "AI 면접 합격 여부. 최종 판정이 적격/조건부 적격이면 true, "
                "보류/부적격이면 false (JSON boolean)"
            ),
        },
    },
})


# 최종 판정 결과: AI가 쓴 피드백 전문 + AI 면접 합격 여부
@dataclass(frozen=True)
class TotalVerdict:
    total_verdict: str
    # true = 합격(적격/조건부 적격), false = 보류/탈락(부적격)
    total: bool


_VERDICT_PATTERN = re.compile(r"최종\s*판정\s*[:：]\s*([^.\n]{0,40})")
_FALSE_VERDICTS = ("부적격", "보류", "탈락")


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


# 최종 피드백 문장의 판정 구절로 합격 여부를 판단한다.
# LLM이 total을 빼먹었거나 JSON이 아닌 문장만 돌려준 경우의 보조 수단.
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
) -> Dict[str, Any]:
    applicant_profile = None
    if profile:
        try:
            applicant_profile = ApplicantProfile(**profile)
        except Exception:
            applicant_profile = None

    pref = preference_object(preference)
    history = history_object(turns or [])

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
            "algorithmVerdict": feedback.verdict.model_dump(),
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


# LLM을 쓸 수 없을 때도 최소한의 최종 피드백을 만든다.
def _fallback_verdict(feedback: FinalFeedbackResponse) -> str:
    decision = (
        "입양 절차를 진행할 수 있습니다."
        if feedback.passed
        else "현재는 추가 상담과 보완이 필요합니다."
    )
    return (
        f"최종 판정: {feedback.verdict.grade}. "
        f"{feedback.personalityAnalysis.overallSummary} {decision}"
    )


# 마지막 사이클: LLM이 모든 자료를 종합한 최종 피드백을 작성한다.
async def generate_total_verdict(
    feedback: FinalFeedbackResponse,
    profile: Optional[Dict[str, Any]] = None,
    preference: Optional[Dict[str, Any]] = None,
    turns: Optional[List[InterviewTurn]] = None,
) -> TotalVerdict:
    try:
        response = await LLM.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=json_text(
                _input_object(feedback, profile, preference, turns)
            )),
        ])
        log_usage("interview.final_verdict", response)
        raw_text = response_text(response)
        if not raw_text.strip():
            # 추론 모델이 토큰 예산을 사고에 다 쓰면 본문이 빈 채로 온다. 한 번 더 시도한다.
            logger.warning(
                "[final_verdict] LLM 응답이 비어 있어 1회 재시도 (finish_reason=%s)",
                response_finish_reason(response),
            )
            response = await LLM.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=json_text(
                    _input_object(feedback, profile, preference, turns)
                )),
            ])
            log_usage("interview.final_verdict.retry", response)
            raw_text = response_text(response)
        data: Dict[str, Any] = {}
        try:
            parsed = extract_json(raw_text)
            if isinstance(parsed, dict):
                data = parsed
            text = str(data.get("total_verdict") or "").strip()
        except Exception:
            # JSON이 아니어도 LLM이 쓴 문장 자체를 사용한다.
            text = raw_text.strip()

        if not text:
            raise ValueError("LLM 최종 피드백이 비어 있다")

        # AI가 내놓은 total을 우선 쓰고, 없으면 판정 문장에서 읽는다.
        total = _coerce_total(data.get("total"))
        if total is None:
            total = decide_total(text, feedback.passed)
        return TotalVerdict(total_verdict=text, total=total)
    except Exception as e:
        logger.warning(
            "[final_verdict] LLM 최종 피드백 실패, 알고리즘 결과로 fallback: %s: %s",
            type(e).__name__,
            e,
        )
        text = _fallback_verdict(feedback)
        return TotalVerdict(
            total_verdict=text,
            total=decide_total(text, feedback.passed),
        )
