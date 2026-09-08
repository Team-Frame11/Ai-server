from typing import Dict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from server.routers.interview import router as interview_router
from server.routers.breed_analysis import router as breed_router
from server.routers.personality_assessment import router as assessment_router
from server.services.questionnaire import QuestionnaireValidationError
app = FastAPI()


@app.exception_handler(QuestionnaireValidationError)
def questionnaire_validation_exception(
    request: Request, exc: QuestionnaireValidationError
) -> JSONResponse:
    body: Dict[str, object] = {
        "detail": str(exc),
    }
    if exc.field is not None:
        body["field"] = exc.field    # 어느 검사에서 문제가 났는지
    if exc.detail is not None:
        body["validation_detail"] = exc.detail  # 구체적인 문제 내용
    return JSONResponse(status_code=400, content=body)


# 아래부터는 각 기능의 라우터를 prefix(주소 앞부분)와 함께 등록한다.
# prefix 를 등록해 두면, 예를 들어 인터뷰 라우터의 "/questions/first" 는
# 실제로는 "/api/v1/ai/interview/questions/first" 주소로 호출된다.

# 면접 질문 흐름
# POST /api/v1/ai/interview/questions/first
# POST /api/v1/ai/interview/questions/follow-up
app.include_router(interview_router, prefix="/api/v1/ai/interview")

# 성격검사 평가 결과 API
# POST /api/v1/ai/assessment/test-result
app.include_router(assessment_router, prefix="/api/v1/ai/assessment")

# 견종 이미지 분석
# POST /api/v1/ai/analyze/breed/breed
app.include_router(breed_router, prefix="/api/v1/ai/analyze/breed")