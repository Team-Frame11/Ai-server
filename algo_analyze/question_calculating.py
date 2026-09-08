from dataclasses import dataclass, field
from typing import Dict, List

# 문항들
QUESTIONS: Dict[str, Dict[str, str]] = {
    "NEO": {
        "responsibility": "귀찮거나 힘들어도 반려동물의 식사·산책·위생 관리는 끝까지 책임진다.",
        "planning": "사료 구매, 예방접종, 병원비 등 양육 전반을 차근차근 계획한다.",
        "emotionalStability": "반려동물이 돌발 행동이나 실수를 해도 당황하지 않고 의연하게 대처한다.",
        "empathy": "아이의 행동이나 기분 변화를 민감하게 감지해 아픔과 불안을 세심히 살핀다.",
        "adaptability": "새로운 양육법이나 훈련 방식을 거부감 없이 즐겁게 받아들인다."
    },
    "DISC": {
        "D": "응급 상황이 발생하면 머뭇거리지 않고 즉각 판단하여 신속히 대처한다.",
        "I": "아낌없는 칭찬과 리액션으로 교감하며 함께 어울리는 시간을 즐긴다.",
        "S": "매일 반복되는 산책과 밥주기 등 일상적인 루틴을 차분하고 꾸준하게 이어나간다.",
        "C": "사료 양이나 훈련 수칙 등 정해진 가이드라인과 세부 기준을 엄격하게 준수한다.",
        "SD": "빠른 대처나 결과보다 아이가 느낄 정서적 평온함과 포용을 최우선으로 둔다."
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
    # DISC
    "D": ("주도성이 낮다", "주도성이 보통이다", "주도성이 강하다"),
    "I": ("사교성이 떨어진다", "사교성이 보통이다", "사교성이 높다"),
    "S": ("안정성이 낮다", "안정성이 보통이다", "안정성이 높다"),
    "C": ("신중성이 낮다", "신중성이 보통이다", "신중성이 높다"),
    # ANGER
    "emotionControl": ("감정 조절이 어렵다", "감정 조절이 보통이다", "감정 조절을 잘한다"),
    "selfControl": ("자제력이 부족하다", "자제력이 보통이다", "자제력이 높다"),
    "impulseControl": ("충동 조절이 어렵다", "충동 조절이 보통이다", "충동 조절을 잘한다"),
    "stressManagement": ("스트레스 관리가 부족하다", "스트레스 관리가 보통이다", "스트레스를 잘 해소한다"),
    "frustrationTolerance": ("좌절 인내력이 낮다", "좌절 인내력이 보통이다", "좌절 인내력이 높다"),
    # PCL-R
    "commitment": ("약속 이행력이 낮다", "약속 이행력이 보통이다", "약속 이행력이 높다"),
    "respectForLife": ("생명 존중 의식이 낮다", "생명 존중 의식이 보통이다", "생명 존중 의식이 높다"),
    "SD": ("정서적 여유가 낮다", "정서적 여유가 보통이다", "정서적 여유가 높다"),
}

# 점수 평가 기준
LOW_SCORE_THRESHOLD = 40
HIGH_SCORE_THRESHOLD = 60

GRADE_HIGH = 80
GRADE_MID = 60

ANGER_RISK_HIGH = 75
ANGER_RISK_MID = 50

PCLR_RISK_EXTREME = 70
PCLR_RISK_HIGH = 50
PCLR_RISK_MID = 30

#점수 환산
def to_percent_5(x: int) -> float:
    #1~5점 원점수를 0~100점으로 환산한다. (1점->0, 3점->50, 5점->100)
    return (x - 1) * 25


def to_percent_4(x: int) -> float:
    #1~4점 원점수를 0~100점으로 환산한다. (1점->0, 3점->약66.7, 4점->100)
    return (x - 1) * (100 / 3)


def to_percent_3(x: int) -> float:
    #0~2점 원점수를 0~100점으로 환산한다. (0점->0, 1점->50, 2점->100)
    return x * 50


# 채점 결과를 담는 곳
@dataclass
class TestResult:
    name: str
    raw: float
    index: float
    grade: str
    scores: Dict[str, float]
    analysis: str = ""
    type: str = field(default="")
    recommendation: str = field(default="")

@dataclass
class FinalResult:
    overall: float
    grade: str
    grade_comment: str
    tests: List[TestResult]
    verdict_flags: List[str] = field(default_factory=list)

# 짧은 문항 해석 반환
def interpret_factor(factor_key: str, percent_score: float) -> str:
    if percent_score < LOW_SCORE_THRESHOLD:
        return INTERPRETATIONS[factor_key][0]
    if percent_score >= HIGH_SCORE_THRESHOLD:
        return INTERPRETATIONS[factor_key][2]
    return INTERPRETATIONS[factor_key][1]

# 문자열로 결합
def build_analysis(keys: List[str], scores: Dict[str, float]) -> str:
    return " ".join(interpret_factor(key, scores[key]) for key in keys)

# 검사별 채점
def score_five_point_test(items: Dict[str, str], answers: List[int]) -> TestResult:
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
    return TestResult("", raw_total, percent, grade, scores, analysis)

# DISC 행동유형 채점(고양이 / 강아지)
def score_disc(answers: List[int]) -> TestResult:
    keys = list(QUESTIONS["DISC"])[:4]
    scores = {key: to_percent_5(answer) for key, answer in zip(keys, answers[:4])}

    raw_total = sum(answers[:4])
    percent = round(raw_total / (5 * 4) * 100, 1)

    analysis = build_analysis(keys, scores)

    ordered = sorted(keys, key=lambda key: scores[key], reverse=True)
    first_type, second_type = ordered[0], ordered[1]

    stability_bonus = answers[4]
    active_score = scores["D"] + scores["I"]
    calm_score = scores["S"] + scores["C"] + stability_bonus
    is_active = active_score >= calm_score

    if is_active:
        pet, pet_reason = "강아지", "활동적 성향으로 강아지가 잘 맞는다"
    else:
        pet, pet_reason = "고양이", "조용한 성향으로 고양이가 잘 맞는다"

    if percent >= GRADE_HIGH:
        grade = "상"
    elif percent >= GRADE_MID:
        grade = "중상"
    else:
        grade = "하"

    type_summary = f"[{first_type}{second_type}형, {pet}: {pet_reason}]"
    return TestResult(
        name="DISC 행동유형",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=analysis + f" {type_summary}",
        type=first_type,
        recommendation=pet,
    )

# 공격성향 채점
def score_anger(answers: List[int]) -> TestResult:
    keys = list(QUESTIONS["ANGER"])
    scores = {key: to_percent_4(answer) for key, answer in zip(keys, answers)}

    raw_total = sum(answers)
    percent = round(raw_total / (4 * len(keys)) * 100, 1)  # 4점 만점 기준 백분율

    analysis = build_analysis(keys, scores)

    # 공격성 위험도 판정
    if percent >= ANGER_RISK_HIGH:
        grade, comment = "위험", "공격성 높음: 양육 부적합"
    elif percent >= ANGER_RISK_MID:
        grade, comment = "주의", "공격성 보통: 주의 필요"
    else:
        grade, comment = "안전", "공격성 낮음: 양육 적합"

    return TestResult(
        name="공격성향",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=f"{analysis} [{comment}]",
    )

# pclr 채점
def score_pclr(answers: List[int]) -> TestResult:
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

    return TestResult(
        name="사이코패스(PCL-R)",
        raw=raw_total,
        index=percent,
        grade=grade,
        scores=scores,
        analysis=f"{analysis} [{comment}]",
    )

# 최종 결과 분석
def comprehensive_verdict(neo_a, disc_a, anger_a, pclr_a) -> FinalResult:
    neo = score_five_point_test(QUESTIONS["NEO"], neo_a)
    neo.name = "NEO-PI"
    disc = score_disc(disc_a)
    anger = score_anger(anger_a)
    pclr = score_pclr(pclr_a)
    results = [neo, disc, anger, pclr]

    overall = round(sum(test.index for test in results) / 4, 1)

    flags: List[str] = []
    if pclr.grade in ("위험", "극위험"):
        flags.append(f"PCL-R {pclr.grade} - 학대 위험 경고")

    weak_tests = [test.name for test in results if test.index < 50]
    if weak_tests:
        flags.append(f"50점 미만: {', '.join(weak_tests)}")

    # 최종 등급 판정
    if overall >= GRADE_HIGH and not flags:
        grade = "적격"
        comment = "양육 적합"
    elif overall < ANGER_RISK_MID or pclr.grade == "극위험":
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
        (final.tests[1], "disc"),
        (final.tests[2], "angerControl"),
        (final.tests[3], "responsibilityEmpathy"),
    ]

    personality_analysis = {}
    for result, section_name in sections:
        item = {
            "scores": result.scores,
            "analysis": result.analysis,
        }

        if section_name == "disc":
            item["type"] = result.type
            item["recommendation"] = result.recommendation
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

#테스트
# 터미널 출력용 (테스트용)
def to_json_string(final: FinalResult) -> str:
    import json
    return json.dumps(to_json_data(final), ensure_ascii=False, indent=2)

def ask(items: Dict[str, str], min_val: int = 1, max_val: int = 5) -> List[int]:
    """문항 텍스트를 화면에 보여주고 사용자에게 점수를 입력받는다."""
    return [int(input(f"{items[key]} ({min_val}~{max_val}): ")) for key in items]


def run_interactive():
    neo = ask(QUESTIONS["NEO"])
    disc = ask(QUESTIONS["DISC"])
    anger = ask(QUESTIONS["ANGER"], 1, 4)
    pclr = ask(QUESTIONS["PCLR"], 0, 2)
    final = comprehensive_verdict(neo, disc, anger, pclr)
    print(to_json_string(final))


if __name__ == "__main__":
    run_interactive()