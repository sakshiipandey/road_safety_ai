"""
ROADGUARD AI 3.0
India's First Multilingual AI-Powered Preventive Road Safety Intelligence Ecosystem.
Centralized configuration and environment management.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    APP_NAME: str = "ROADGUARD AI 3.0"
    APP_FULL_NAME: str = (
        "India's First Multilingual AI-Powered Preventive Road Safety Intelligence Ecosystem"
    )
    APP_VERSION: str = "3.0.0"
    TAGLINE: str = "Predict. Explain. Speak. Route. Prioritize. Prevent."
    COMPETITION: str = "Road Safety Hackathon 2027"
    THEME: str = "Safer Speeds on Indian Rural Roads and Highways"

    ENVIRONMENT: str = os.getenv("ROADGUARD_ENV", "development")
    DEBUG: bool = os.getenv("ROADGUARD_DEBUG", "false").lower() == "true"

    # Security & Auth
    SECRET_KEY: str = os.getenv(
        "ROADGUARD_SECRET_KEY",
        "dev-only-change-me-in-production-roadguard-ai-v3",
    )
    TOKEN_ALGORITHM: str = os.getenv("ROADGUARD_TOKEN_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ROADGUARD_ACCESS_TOKEN_EXPIRE_MINUTES", "480")
    )

    # Directories & Database
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
    METADATA_DIR: Path = DATA_DIR / "metadata"
    OSM_CACHE_DIR: Path = RAW_DATA_DIR / "osm_cache"
    WEATHER_CACHE_DIR: Path = RAW_DATA_DIR / "weather_cache"
    SARVAM_CACHE_DIR: Path = RAW_DATA_DIR / "sarvam_cache"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    LOG_DIR: Path = BASE_DIR / "logs"

    DATABASE_URL: str = os.getenv(
        "ROADGUARD_DATABASE_URL",
        f"sqlite:///{(DATA_DIR / 'roadguard.db').as_posix()}",
    )

    # Backend API
    API_HOST: str = os.getenv("ROADGUARD_API_HOST", "127.0.0.1")
    API_PORT: int = int(os.getenv("ROADGUARD_API_PORT", "8000"))
    API_BASE_URL: str = os.getenv("ROADGUARD_API_BASE_URL", "http://127.0.0.1:8000")
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "ROADGUARD_CORS_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501",
        ).split(",")
        if origin.strip()
    ]

    # External Open Data APIs
    OVERPASS_URL: str = os.getenv(
        "ROADGUARD_OVERPASS_URL", "https://overpass-api.de/api/interpreter"
    )
    OPEN_METEO_URL: str = os.getenv(
        "ROADGUARD_OPEN_METEO_URL", "https://api.open-meteo.com/v1/forecast"
    )
    OPEN_METEO_ARCHIVE_URL: str = os.getenv(
        "ROADGUARD_OPEN_METEO_ARCHIVE_URL",
        "https://archive-api.open-meteo.com/v1/archive",
    )
    REQUEST_TIMEOUT_SECONDS: int = int(
        os.getenv("ROADGUARD_REQUEST_TIMEOUT_SECONDS", "15")
    )

    # Sarvam AI Multilingual Intelligence (Never expose key to frontend)
    SARVAM_API_KEY: str = os.getenv("SARVAM_API_KEY", "")
    SARVAM_BASE_URL: str = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai")
    SARVAM_STT_MODEL: str = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
    SARVAM_TRANSLATE_MODEL: str = os.getenv("SARVAM_TRANSLATE_MODEL", "sarvam-translate:v1")
    SARVAM_TTS_MODEL: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")
    SARVAM_LLM_MODEL: str = os.getenv("SARVAM_LLM_MODEL", "sarvam-105b")
    SARVAM_TIMEOUT_SECONDS: int = int(os.getenv("SARVAM_TIMEOUT_SECONDS", "25"))
    SARVAM_MAX_RPM: int = int(os.getenv("SARVAM_MAX_RPM", "60"))
    SARVAM_USAGE_LOG: Path = LOG_DIR / "sarvam_usage.jsonl"

    # Optional Fallback LLM Credentials
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    COPILOT_LLM_MODEL: str = os.getenv("ROADGUARD_COPILOT_MODEL", "llama-3.3-70b-versatile")

    # Privacy & Uploads
    VOICE_RETENTION_SECONDS: int = 0  # Ephemeral: raw audio processed in-memory and never persisted
    MAX_IMAGE_SIZE_BYTES: int = int(
        os.getenv("ROADGUARD_MAX_IMAGE_SIZE_BYTES", str(10 * 1024 * 1024))
    )
    MAX_VIDEO_SIZE_BYTES: int = int(
        os.getenv("ROADGUARD_MAX_VIDEO_SIZE_BYTES", str(50 * 1024 * 1024))
    )
    MAX_AUDIO_SIZE_BYTES: int = int(
        os.getenv("ROADGUARD_MAX_AUDIO_SIZE_BYTES", str(15 * 1024 * 1024))
    )
    ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")
    ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".aac")
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = int(
        os.getenv("ROADGUARD_RATE_LIMIT_RPM", "180")
    )

    # ML & Vision Artifacts
    ML_MODELS_DIR: Path = BASE_DIR / "ml" / "models"
    YOLO_WEIGHTS_PATH: Path = Path(
        os.getenv(
            "ROADGUARD_YOLO_WEIGHTS",
            str(ML_MODELS_DIR / "roadguard_yolo.pt"),
        )
    )
    YOLO_ONNX_PATH: Path = Path(
        os.getenv(
            "ROADGUARD_YOLO_ONNX",
            str(ML_MODELS_DIR / "roadguard_yolo.onnx"),
        )
    )
    MODEL_MONITOR_LOG: Path = LOG_DIR / "prediction_monitoring.jsonl"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.SAMPLE_DATA_DIR,
            cls.METADATA_DIR,
            cls.OSM_CACHE_DIR,
            cls.WEATHER_CACHE_DIR,
            cls.SARVAM_CACHE_DIR,
            cls.UPLOAD_DIR,
            cls.LOG_DIR,
            cls.ML_MODELS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
