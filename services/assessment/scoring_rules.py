from dataclasses import dataclass, field
from typing import Dict, List
from pydantic import BaseModel

# 문항들
QUESTIONS: Dict[str, Dict[str, str]] = {
    "NEO": {
        "responsibility": "귀찮거나 힘들어도 반려동물의 식사·산책·위생 관리는 끝까지 책임진다.",
        "planning": "사료 구매, 예방접종, 병원비 등 양육 전반을 차근차근 계획한다.",
        "emotionalStability": "반려동물이 돌발 행동이나 실수를 해도 당황하지 않고 의연하게 대처한다.",
        "empathy": "아이의 행동이나 기분 변화를 민감하게 감지해 아픔과 불안을 세심히 살핀다.",
        "adaptability": "새로운 양육법이나 훈련 방식을 거부감 없이 즐겁게 받아들인다."
    },
    "ANGER": {
        "emotionControl": "답답해도 물건을 던지거나 소리 지르지 않는다.",
        "selfControl": "상대가 실수해도 멈추어 생각한다.",
        "impulseControl": "순간 기분으로 거친 말·행동을 하지 않는다.",
        "stressManagement": "격한 감정을 건강하게 해소한다.",
        "frustrationTolerance": "성가신 상황이 계속돼도 이성을 잃지 않는다.",
    },
    "PCLR": {
        "empathy": "타인의 고통에 진심으로 공감하고 미안함을 느낀다.",
        "responsibility": "관리 소홀 시 강한 양심의 가책을 느낀다.",
        "selfControl": "충동으로 무책임한 행동을 하지 않는다.",
        "commitment": "생애 전체 의무에 대한 약속을 잘 지킨다.",
        "respectForLife": "대상을 자신의 이익을 위한 도구로 이용하지 않는다.",
    },
}

# 짧은 분석 문장들
INTERPRETATIONS: Dict[str, tuple] = {
    # NEO-PI
    "responsibility": ("책임감이 부족하다", "책임감이 보통이다", "책임감이 강하다"),
    "planning": ("계획성이 낮다", "계획성이 보통이다", "계획성이 높다"),
    "emotionalStability": ("정서적 안정성이 낮다", "정서적 안정성이 보통이다", "정서적 안정성이 높다"),
    "empathy": ("공감 능력이 부족하다", "공감 능력이 보통이다", "공감 능력이 높다"),
    "adaptability": ("환경 적응력이 낮다", "환경 적응력이 보통이다", "환경 적응력이 높다"),
    # ANGER
    "emotionControl": ("감정 조절이 어렵다", "감정 조절이 보통이다", "감정 조절을 잘한다"),
    "selfControl": ("자제력이 부족하다", "자제력이 보통이다", "자제력이 높다"),
    "impulseControl": ("충동 조절이 어렵다", "충동 조절이 보통이다", "충동 조절을 잘한다"),
    "stressManagement": ("스트레스 관리가 부족하다", "스트레스 관리가 보통이다", "스트레스를 잘 해소한다"),
    "frustrationTolerance": ("좌절 인내력이 낮다", "좌절 인내력이 보통이다", "좌절 인내력이 높다"),
    # PCL-R
    "commitment": ("약속 이행력이 낮다", "약속 이행력이 보통이다", "약속 이행력이 높다"),
    "respectForLife": ("생명 존중 의식이 낮다", "생명 존중 의식이 보통이다", "생명 존중 의식이 높다"),
}

# 점수 평가 기준
LOW_SCORE_THRESHOLD = 40
HIGH_SCORE_THRESHOLD = 60

GRADE_HIGH = 80
GRADE_MID = 60

# AI 면접 심사 기준: 보통 수준(평균 50점)이면 바로 합격
# - overall 50점 이상 + 위험 플래그 없음 → 적격
# - overall 40점 이상 + PCL-R 극위험 아님 → 조건부 적격 이상(입양 가능)
READY_OVERALL_LINE = 50
PASS_OVERALL_LINE = 40
PASS_ANGER_LINE = 40

ANGER_RISK_HIGH = 75
ANGER_RISK_MID = 50

PCLR_RISK_EXTREME = 70
PCLR_RISK_HIGH = 50
PCLR_RISK_MID = 30

#점수 환산
def to_percent_5(x: int) -> float:
    #1~5점 원점수를 0~100점으로 환산
    return (x - 1) * 25


def to_percent_4(x: int) -> float:
    #1~4점 원점수를 0~100점으로 환산
    return (x - 1) * (100 / 3)


def to_percent_3(x: int) -> float:
    #0~2점 원점수를 0~100점으로 환산
    return x * 50


# 채점 결과를 담는 곳
# @dataclass
class TestResult(BaseModel):
    name: str
    raw: float
    index: float
    grade: str
    scores: Dict[str, float]
    analysis: str = ""
    type: str = ""
    recommendation: str = ""

@dataclass
class FinalResult:
    overall: float
    grade: str
    grade_comment: str
    tests: List[TestResult]
    verdict_flags: List[str] = field(default_factory=list)

# 짧은 문항 해석 반환
# 문항 1개의 점수 구간에 맞는 짧은 해석 문장 반환
def interpret_factor(factor_key: str, percent_score: float) -> str:
    if percent_score < LOW_SCORE_THRESHOLD:
        return INTERPRETATIONS[factor_key][0]
    if percent_score >= HIGH_SCORE_THRESHOLD:
        return INTERPRETATIONS[factor_key][2]
    return INTERPRETATIONS[factor_key][1]

# 문자열로 결합
# 문항별 해석 문장을 공백으로 결합
def build_analysis(keys: List[str], scores: Dict[str, float]) -> str:
    return " ".join(interpret_factor(key, scores[key]) for key in keys)

# 검사별 채점
# NEO-PI(1~5 리커트) 채점
def score_five_point_test(items: Dict[str, str], answers: List[int]) -> TestResult:
    global NEO_FINAL

    keys = list(items)
    scores = {key: to_percent_5(answer) for key, answer in zip(keys, answers)}

    raw_total = sum(answers)
    percent = round(raw_total / (5 * len(items)) * 100, 1)

    if percent >= GRADE_HIGH:
        grade = "상"
    elif percent >= GRADE_MID:
        grade = "중상"
    else:
        grade = "하"

    analysis = build_analysis(keys, scores)

    NEO_FINAL = TestResult(
        name="",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=analysis,
    )

    return NEO_FINAL

# 공격성향 채점
def score_anger(answers: List[int]) -> TestResult:
    global ANGER_FINAL

    keys = list(QUESTIONS["ANGER"])
    scores = {key: to_percent_4(answer) for key, answer in zip(keys, answers)}

    raw_total = sum(answers)
    percent = round(raw_total / (4 * len(keys)) * 100, 1)  # 4점 만점 기준 백분율

    analysis = build_analysis(keys, scores)

    # 공격성 위험도 판정
    # 이 검사는 "답답해도 물건을 던지거나 소리 지르지 않는다" 같은 억제 문항이므로
    # 백분율이 높을수록 공격성이 낮은(안전한) 사람이다.
    if percent >= ANGER_RISK_HIGH:
        grade, comment = "안전", "공격성 낮음: 양육 적합"
    elif percent >= ANGER_RISK_MID:
        grade, comment = "주의", "공격성 보통: 주의 필요"
    else:
        grade, comment = "위험", "공격성 높음: 양육 부적합"

    ANGER_FINAL = TestResult(
        name="공격성향",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=f"{analysis} [{comment}]",
    )

    return ANGER_FINAL

# pclr 채점
def score_pclr(answers: List[int]) -> TestResult:
    global PCLR_FINAL

    keys = list(QUESTIONS["PCLR"])
    scores = {key: to_percent_3(answer) for key, answer in zip(keys, answers)}

    raw_total = sum(answers)
    percent = round(raw_total / (2 * len(keys)) * 100, 1)  # 2점 만점 기준 백분율

    analysis = build_analysis(keys, scores)

    risk = round(100 - percent, 1)
    if risk >= PCLR_RISK_EXTREME:
        grade, comment = "극위험", "고위험군: 양육 보류, 전문 상담 필요"
    elif risk >= PCLR_RISK_HIGH:
        grade, comment = "위험", "중등도 위험: 정밀 평가 필요"
    elif risk >= PCLR_RISK_MID:
        grade, comment = "주의", "경계군: 보완 필요"
    else:
        grade, comment = "안전", "안전"

    PCLR_FINAL = TestResult(
        name="사이코패스(PCL-R)",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=f"{analysis} [{comment}]",
    )

    return PCLR_FINAL

class QuestionairreScoring(BaseModel):
    NEO: TestResult
    ANGER: TestResult
    PCLR: TestResult

_SAMPLE_NEO_ANSWERS = [3, 3, 3, 3, 3]
_SAMPLE_ANGER_ANSWERS = [2, 2, 2, 2, 2]
_SAMPLE_PCLR_ANSWERS = [2, 2, 2, 2, 2]

score_five_point_test(QUESTIONS["NEO"], _SAMPLE_NEO_ANSWERS)
score_anger(_SAMPLE_ANGER_ANSWERS)
score_pclr(_SAMPLE_PCLR_ANSWERS)

result = QuestionairreScoring(
    NEO=NEO_FINAL,
    ANGER=ANGER_FINAL,
    PCLR=PCLR_FINAL
)

neo_json = NEO_FINAL.model_dump()
anger_json = ANGER_FINAL.model_dump()
pclr_json = PCLR_FINAL.model_dump()

# 최종 결과 분석
def comprehensive_verdict(neo_a, anger_a, pclr_a) -> FinalResult:
    neo = score_five_point_test(QUESTIONS["NEO"], neo_a)
    neo.name = "NEO-PI"
    anger = score_anger(anger_a)
    pclr = score_pclr(pclr_a)
    results = [neo, anger, pclr]

    overall = round(sum(test.index for test in results) / len(results), 1)

    flags: List[str] = []
    if pclr.grade in ("위험", "극위험"):
        flags.append(f"PCL-R {pclr.grade} - 학대 위험 경고")

    weak_tests = [test.name for test in results if test.index < PASS_OVERALL_LINE]
    if weak_tests:
        flags.append(f"50점 미만: {', '.join(weak_tests)}")

    # 최종 등급 판정
    if overall >= READY_OVERALL_LINE and not flags:
        grade = "적격"
        comment = "양육 적합"
    elif overall < PASS_OVERALL_LINE or pclr.grade == "극위험":
        grade = "부적격"
        comment = "양육 비권장"
    else:
        grade = "조건부 적격"
        comment = "보완 필요"

    if flags:
        comment = f"{comment} [보완 필요]"

    return FinalResult(
        overall=overall,
        grade=grade,
        grade_comment=comment,
        tests=results,
        verdict_flags=flags,
    )

# json 변환
def to_json_data(final: FinalResult) -> dict:
    sections = [
        (final.tests[0], "neoPi"),
        (final.tests[1], "angerControl"),
        (final.tests[2], "responsibilityEmpathy"),
    ]

    personality_analysis = {}
    for result, section_name in sections:
        item = {
            "scores": result.scores,
            "analysis": result.analysis,
        }
        personality_analysis[section_name] = item

    verdict = {
        "overall": final.overall,
        "grade": final.grade,
        "gradeComment": final.grade_comment,
        "flags": final.verdict_flags,
    }

    return {
        "personalityAnalysis": personality_analysis,
        "verdict": verdict,
    }


# ===== 프론트엔드 간단 채점 응답 =====
# {"neo": 80, "anger": 100, "pclr": 70, "total": false} 형태의 NEO/ANGER/PCLR 요약을 만든다.
# PREF 점수는 questionnaire_scoring에서 별도로 붙인다.
#
# 점수는 각 검사의 백분율(index)을 정수로 반올림한 값이며, 세 검사 모두
# "값이 높을수록 좋다"로 방향을 통일한다.
#   - neo:   NEO-PI 백분율       (책임감·계획성 등 양육 역량, 높을수록 좋음)
#   - anger: 공격성 억제 백분율   (높을수록 공격성 낮음)
#   - pclr:  PCL-R 백분율        (높을수록 안전, 위험도 = 100 - pclr)
#
# total은 입양 가능 여부로, 아래 중 하나라도 해당하면 false(부적격)이다.
#   1. PCL-R 위험도(risk = 100 - pclr 백분율) >= PCLR_RISK_EXTREME(70) : 극위험군, 학대 위험
#   2. anger 백분율 < PASS_ANGER_LINE(40)                            : 공격성 관리 위험군
#   3. 세 검사 평균(overall) < PASS_OVERALL_LINE(40)                  : 전반적 준비 부족
def simple_adoption_summary(final: FinalResult) -> Dict[str, object]:
    neo, anger, pclr = final.tests[0], final.tests[1], final.tests[2]
    pclr_risk = round(100 - pclr.index, 1)

    total = not (
        pclr_risk >= PCLR_RISK_EXTREME
        or anger.index < PASS_ANGER_LINE
        or final.overall < PASS_OVERALL_LINE
    )

    return {
        "neo": int(round(neo.index)),
        "anger": int(round(anger.index)),
        "pclr": int(round(pclr.index)),
        "total": bool(total),
    }

# #테스트
# # 터미널 출력용 (테스트용)
# def to_json_string(final: FinalResult) -> str:
#     import json
#     return json.dumps(to_json_data(final), ensure_ascii=False, indent=2)
#
# def ask(items: Dict[str, str], min_val: int = 1, max_val: int = 5) -> List[int]:
#     """문항 텍스트를 화면에 보여주고 사용자에게 점수를 입력받는다."""
#     return [int(input(f"{items[key]} ({min_val}~{max_val}): ")) for key in items]
#
#
# # 터미널에서 검사를 직접 답하며 채점 결과를 확인한다
# def run_interactive():
#     neo = ask(QUESTIONS["NEO"])
#     anger = ask(QUESTIONS["ANGER"], 1, 4)
#     pclr = ask(QUESTIONS["PCLR"], 0, 2)
#     final = comprehensive_verdict(neo, anger, pclr)
#     print(to_json_string(final))
#
#
# if __name__ == "__main__":
#     run_interactive()