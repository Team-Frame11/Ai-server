from server.schemas.assessment import (
    PersonalityTestRequest,
    PersonalityTestResponse,
    ScoreItem,
    VerdictItem,
)
from algo_analyze.question_calculating import (
    comprehensive_verdict,
    to_json_data,
)

# 예시로 백엔드 서버 URL 적어둠
PROFILE_BACKEND_API_BASE_URL = "https://api.internal.example.com/v1/profiles"


def run_personality_assessment(payload: PersonalityTestRequest) -> PersonalityTestResponse:
    final = comprehensive_verdict(
        neo_a=payload.neo,
        disc_a=payload.disc,
        anger_a=payload.anger,
        pclr_a=payload.pclr,
    )

    data = to_json_data(final)

    return PersonalityTestResponse(
        personalityAnalysis={
            section: ScoreItem(
                scores=item["scores"],
                analysis=item["analysis"],
                type=item.get("type"),
                recommendation=item.get("recommendation"),
            )
            for section, item in data["personalityAnalysis"].items()
        },
        verdict=VerdictItem(
            overall=data["verdict"]["overall"],
            grade=data["verdict"]["grade"],
            gradeComment=data["verdict"]["gradeComment"],
            flags=data["verdict"]["flags"],
        ),
        raw_request={
            "neo": payload.neo,
            "disc": payload.disc,
            "anger": payload.anger,
            "pclr": payload.pclr,
        },
    )