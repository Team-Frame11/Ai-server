import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from typing import Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.breed_analysis import router as breed_router
from api.interview import router as interview_router
from api.personality_assessment import scoring_router
from repositories.redis_client import check_redis_connection
from services.assessment.questionnaire import QuestionnaireValidationError
from services.recommendation.breed_catalog import (
    BREED_SYNC_ENABLED,
    BREED_SYNC_HOUR,
    breed_sync_configured,
    breed_sync_loop,
    sync_breed_catalog_if_stale,
    RESCUE_API_BASE_URL,
    RESCUE_SYNC_HOUR,
    rescue_breed_sync_loop,
)

logger = logging.getLogger("uvicorn.error")


# 서버 시작 시 Redis 연결을 확인
@asynccontextmanager
async def lifespan(app: FastAPI):
    ok = await check_redis_connection()
    if ok:
        logger.info("Redis 연결 성공 - 설문/면접 세션 저장 준비 완료")
    else:
        logger.warning("Redis 연결 실패 - localhost:6379에서 Redis가 실행 중인지 확인하세요")

    # 일반 백엔드 품종 DB(breed.json)를 시작 시 한 번 확인하고,
    # 이후 매일 오전 5시에 백엔드 GET 엔드포인트로 갱신한다.
    # BACKEND_BREED_API_URL이 아직 없으면 동기화하지 않고 건너뛴다.
    breed_sync_task = None
    if BREED_SYNC_ENABLED and breed_sync_configured():
        try:
            refreshed = await sync_breed_catalog_if_stale()
        except Exception as e:
            logger.warning(
                "품종 DB 동기화 실패(백엔드 품종 DB 서버가 응답하는지 확인하세요): %s: %s",
                type(e).__name__,
                e,
            )
            refreshed = None
        if refreshed is not None:
            logger.info("품종 DB 동기화 완료 - %d종", refreshed)

        breed_sync_task = asyncio.create_task(breed_sync_loop(), name="breed-catalog-sync")
        logger.info("품종 DB 동기화 스케줄 등록 - 매일 오전 %d시 breed.json 갱신", BREED_SYNC_HOUR)
    else:
        logger.info(
            "품종 DB 동기화 비활성화 - BACKEND_BREED_API_URL을 설정하면 시작됩니다"
        )

    # 품종 목록 동기화 스케줄 등록 - 매일 아침 6시에 실행
    # Redis에 목록이 비어 있으면 시작하자마자 한 번 받아온다.
    rescue_sync_task = None
    if RESCUE_API_BASE_URL:
        rescue_sync_task = asyncio.create_task(rescue_breed_sync_loop(), name="rescue-breed-catalog-sync")
        logger.info("품종 목록 동기화 스케줄 등록 - 매일 아침 %d시 Redis 품종 목록 갱신", RESCUE_SYNC_HOUR)
    else:
        logger.info("품종 목록 동기화 비활성화 - RESCUE_API_BASE_URL을 설정하면 시작됩니다")

    try:
        yield
    finally:
        for task in (breed_sync_task, rescue_sync_task):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task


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

# AI 면접 흐름 (총 9문항) + 최종 결과
# POST /api/v1/ai/interview/questions/first      assessment_id -> 첫 질문
# POST /api/v1/ai/interview/questions/follow-up  assessment_id + answer -> 다음 질문
# POST /api/v1/ai/interview/result               최종 피드백 + 견종 추천 한 번에
app.include_router(interview_router, prefix="/api/v1/ai/interview")

# 알고리즘 검사 채점 API (AI 미사용)
# POST /api/v1/assessment (4개 검사 채점 -> assessment_id로 설문+프로필 저장 -> 점수 요약)
app.include_router(scoring_router, prefix="/api/v1/assessment")

# 견종 이미지 분석
# POST /api/v1/ai/breed/analyze
app.include_router(breed_router, prefix="/api/v1/ai/breed")
