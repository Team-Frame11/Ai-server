import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from typing import Dict

# 모듈 import 시점에 os.getenv를 읽으므로, 다른 import보다 .env를 먼저 적용한다.
import config  # noqa: F401

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.breed_analysis import router as breed_router
from api.interview import router as interview_router
from api.personality_assessment import scoring_router
from repositories.redis_client import check_redis_connection
from services.assessment.questionnaire import QuestionnaireValidationError
from services.llm.image_classifier import model_status as breed_model_status
from services.recommendation.breed_analysis import callback_status as breed_callback_status
from services.recommendation.breed_catalog import (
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

    # 견종 분석 준비 상태를 기동 시점에 남긴다.
    # 여기서 경고가 뜨면 요청에는 200 ACK만 나가고 결과는 백엔드로 오지 않는다.
    breed_model = breed_model_status()
    if not breed_model["weights_found"]:
        logger.warning(
            "견종 분석 모델 가중치 없음 - POST /api/ai/breed/analyze 분석이 실패합니다: %s "
            "(BREED_MODEL_DIR 지정 또는 가중치 볼륨 마운트 필요)",
            breed_model["weights_path"],
        )

    callback = breed_callback_status()
    if not callback["url_configured"]:
        logger.warning("BREED_CALLBACK_URL 미설정 - 품종 분석 결과를 백엔드로 보낼 수 없습니다")
    else:
        logger.info("품종 분석 콜백 대상: %s (auth=%s)", callback["url"], callback["auth"])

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
        for task in (rescue_sync_task,):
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
# POST /api/ai/interview/questions/first      assessment_id -> 첫 질문
# POST /api/ai/interview/questions/follow-up  assessment_id + answer -> 다음 질문
# POST /api/ai/interview/result               최종 피드백 + 견종 추천 한 번에
app.include_router(interview_router, prefix="/api/ai/interview")

# 알고리즘 검사 채점 API (AI 미사용)
# POST /api/assessment (4개 검사 채점 -> assessment_id로 설문+프로필 저장 -> 점수 요약)
app.include_router(scoring_router, prefix="/api/assessment")

# 견종 이미지 분석
# POST /api/ai/breed/analyze
app.include_router(breed_router, prefix="/api/ai/breed")
