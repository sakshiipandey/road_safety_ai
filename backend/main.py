"""
ROADGUARD AI 2.0 — FastAPI Application Entrypoint.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import router as api_router
from config import settings
from database.connection import get_db
from database.init_db import init_database
from integrations.sarvam_ai import SarvamClient
from ml.inference.predictor import MLRiskPredictor
from ml.inference.severity_predictor import SeverityPredictor

settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(settings.LOG_DIR / "roadguard_api.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("roadguard.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    logger.info("%s v%s API started.", settings.APP_NAME, settings.APP_VERSION)
    yield


app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description=settings.APP_FULL_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please check server logs."},
    )


@app.get("/health", tags=["System"])
def health_check():
    """Health-check endpoint verifying database connectivity and ML model readiness."""
    db_ok = False
    segment_count = 0
    complaint_count = 0
    try:
        with get_db() as conn:
            segment_count = conn.execute("SELECT COUNT(*) FROM road_segments").fetchone()[0]
            complaint_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            db_ok = True
    except Exception as exc:
        logger.error("Health check DB error: %s", exc)

    predictor = MLRiskPredictor()
    sev_predictor = SeverityPredictor()
    return {
        "status": "healthy" if db_ok else "degraded",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "database_connected": db_ok,
        "segments_loaded": segment_count,
        "complaints_loaded": complaint_count,
        "ml_model_ready": predictor.is_ready,
        "severity_model_ready": sev_predictor.is_ready,
        "sarvam_configured": SarvamClient().is_configured,
    }


app.include_router(api_router)
