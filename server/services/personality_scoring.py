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
from ai.preference.breed_recommendation import recommend_breeds_ai
from server.services.questionnaire import QuestionnaireValidationError

# 예시 백엔드 API 서버
PROFILE_BACKEND_API_BASE_URL = "https://api.internal.example.com/v1/profiles"


# 성격검사 전체 평가 실행
async def run_personality_assessment(payload: PersonalityTestRequest) -> PersonalityTestResponse:
    final = comprehensive_verdict(
        neo_a=payload.neo,
        anger_a=payload.anger,
        pclr_a=payload.pclr,
    )

    data = to_json_data(final)

    try:
        preference_result = await recommend_breeds_ai(payload.preference) if payload.preference else None
    except QuestionnaireValidationError as e:
        preference_result = {"error": str(e)}

    return PersonalityTestResponse(
        personalityAnalysis={
            section: ScoreItem(
                scores=item["scores"],
                analysis=item["analysis"],
            )
            for section, item in data["personalityAnalysis"].items()
        },
        verdict=VerdictItem(
            overall=data["verdict"]["overall"],
            grade=data["verdict"]["grade"],
            gradeComment=data["verdict"]["gradeComment"],
            flags=data["verdict"]["flags"],
        ),
        preferenceMatching=preference_result,
        raw_request={
            "neo": payload.neo,
            "preference": payload.preference,
            "anger": payload.anger,
            "pclr": payload.pclr,
        },
    )