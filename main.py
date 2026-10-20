import logging
import os
from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.breed_analysis import router as breed_router
from api.breed_recommendation import router as breed_recommendation_router
from api.interview import router as interview_router
from api.personality_assessment import router as assessment_router, scoring_router
from repositories.redis_client import check_redis_connection
from services.assessment.questionnaire import QuestionnaireValidationError

logger = logging.getLogger("uvicorn.error")


# 서버 시작 시 Redis 연결을 확인
@asynccontextmanager
async def lifespan(app: FastAPI):
    ok = await check_redis_connection()
    if ok:
        logger.info("Redis 연결 성공 - 면접 세션 저장 준비 완료")
    else:
        logger.warning("Redis 연결 실패 - localhost:6379에서 Redis가 실행 중인지 확인하세요")
    yield


app = FastAPI(lifespan=lifespan)

# CORS 설정
_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    # allow_origins="*" 와 allow_credentials=True 조합은 브라우저가 거부하므로 분기한다.
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 검사 답안 검증 에러를 400 + 필드 정보로 통일된 응답으로 변환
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

# 면접 질문 흐름
# POST /api/v1/ai/interview/questions/first
# POST /api/v1/ai/interview/questions/follow-up
# GET  /api/v1/ai/interview/session/{session_id}
# POST /api/v1/ai/interview/finalize
app.include_router(interview_router, prefix="/api/v1/ai/interview")

# 알고리즘 검사 채점 API (AI 미사용)
# POST /api/v1/assessment (4개 검사 채점·저장 -> 점수 요약 + assessment_id)
app.include_router(scoring_router, prefix="/api/v1/assessment")

# AI 최종 피드백 API
# POST /api/v1/ai/assessment/test-result (assessment_id -> NEO/ANGER/PCLR AI 최종 피드백)
app.include_router(assessment_router, prefix="/api/v1/ai/assessment")

# 견종 이미지 분석
# POST /api/v1/ai/breed/analyze
app.include_router(breed_router, prefix="/api/v1/ai/breed")

# PREF 알고리즘 후보 + AI 성격 분석/NEO·ANGER·PCLR·프로필·AI 면접 기반 LLM 견종 추천
# POST /api/v1/ai/breeds/recommend
app.include_router(breed_recommendation_router, prefix="/api/v1/ai/breeds")
