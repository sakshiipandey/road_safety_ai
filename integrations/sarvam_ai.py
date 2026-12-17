"""
ROADGUARD AI 3.0 — Sarvam AI Multilingual REST Client & Governance Layer.

Implements verified endpoints from https://docs.sarvam.ai/:
1. Saaras v4 STT:           POST /speech-to-text (model="saaras:v4")
2. Sarvam Translate v1:     POST /translate (model="sarvam-translate:v1" / "mayura:v1")
3. Bulbul v4 Flash TTS:     POST /text-to-speech (model="bulbul:v4-flash")
4. Sarvam 105B Chat:        POST /v2/chat/completions (model="sarvam-105b")
5. Sarvam Vision Doc AI:    POST /doc-ai/v1/job/parse + /status + /results

GOVERNANCE & RELIABILITY:
- Reads SARVAM_API_KEY strictly from environment (`config.settings`).
- Enforces timeouts, retries with backoff, rate limiting, disk translation caching,
  quota-exhaustion handling (HTTP 429), and usage telemetry logging.
- Gracefully degrades when key is absent or API is offline without fabricating outputs.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Deque, Dict, List, Optional, Tuple

import requests

from config import settings

# Supported Bulbul v4 Flash TTS language codes per docs.sarvam.ai
BULBUL_TTS_LANGUAGES = {
    "en-IN",
    "hi-IN",
    "bn-IN",
    "ta-IN",
    "te-IN",
    "kn-IN",
    "ml-IN",
    "mr-IN",
    "gu-IN",
    "pa-IN",
    "od-IN",
}

BULBUL_SPEAKERS: List[str] = [
    "shubh",
    "anushka",
    "meera",
    "arvind",
    "maya",
    "manisha",
    "vidya",
    "arya",
]

ROAD_KEYTERMS: List[str] = [
    "pothole",
    "gaddhe",
    "NH-48",
    "NH-44",
    "NH-75",
    "SH-17",
    "highway",
    "streetlight",
    "waterlogging",
    "barricade",
    "junction",
    "speed breaker",
    "chevron sign",
]

# Regex patterns to preserve road codes, GPS coordinates, and measurements during translation
PRESERVE_TERM_PATTERN = re.compile(
    r"\b(?:NH|SH|MDR|VR|RG)-[A-Z0-9-]+\b|\bRG-CMP-\d{4}-\d+\b|\b\d+(?:\.\d+)?\s?(?:km/h|km|m|mm/hr|lakhs?)\b",
    re.IGNORECASE,
)


class SarvamAPIError(RuntimeError):
    """Base error for Sarvam AI REST interactions."""


class SarvamQuotaExhaustedError(SarvamAPIError):
    """Raised when Sarvam AI returns HTTP 429 or quota exhaustion."""


class SarvamClient:
    """Thread-safe, rate-limited, cached REST client for Sarvam AI services."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = (api_key if api_key is not None else settings.SARVAM_API_KEY).strip()
        self.base_url = settings.SARVAM_BASE_URL.rstrip("/")
        self.timeout = settings.SARVAM_TIMEOUT_SECONDS
        self._call_times: Deque[float] = deque()
        self._lock = Lock()
        self._usage_stats: Dict[str, int] = {
            "stt_calls": 0,
            "translate_calls": 0,
            "translate_cache_hits": 0,
            "tts_calls": 0,
            "llm_calls": 0,
            "vision_doc_calls": 0,
            "errors": 0,
            "quota_hits": 0,
        }

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def get_usage_stats(self) -> Dict[str, Any]:
        return {
            "sarvam_configured": self.is_configured,
            "models": {
                "stt": settings.SARVAM_STT_MODEL,
                "translate": settings.SARVAM_TRANSLATE_MODEL,
                "tts": settings.SARVAM_TTS_MODEL,
                "llm": settings.SARVAM_LLM_MODEL,
                "vision_doc_ai": "/doc-ai/v1/job/parse",
            },
            "counters": dict(self._usage_stats),
        }

    def _enforce_rate_limit(self) -> None:
        now = time.time()
        with self._lock:
            while self._call_times and self._call_times[0] < now - 60.0:
                self._call_times.popleft()
            if len(self._call_times) >= settings.SARVAM_MAX_RPM:
                raise SarvamQuotaExhaustedError(
                    "Local Sarvam API client rate limit reached (RPM cap). Retry shortly."
                )
            self._call_times.append(now)

    def _log_usage(self, service: str, status: str, detail: str = "") -> None:
        try:
            settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "service": service,
                "status": status,
                "detail": detail[:200],
            }
            with settings.SARVAM_USAGE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        if not self.is_configured:
            raise SarvamAPIError("SARVAM_API_KEY is not configured.")

        self._enforce_rate_limit()
        url = f"{self.base_url}{path}"
        req_headers = {"api-subscription-key": self.api_key}
        if headers:
            req_headers.update(headers)

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.request(
                    method=method,
                    url=url,
                    headers=req_headers,
                    json=json_body,
                    data=data,
                    files=files,
                    timeout=self.timeout,
                )
                if resp.status_code == 429:
                    self._usage_stats["quota_hits"] += 1
                    raise SarvamQuotaExhaustedError(
                        "Sarvam AI API quota/rate limit exhausted (HTTP 429)."
                    )
                if resp.status_code >= 500 and attempt < max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    raise SarvamAPIError(f"Sarvam API HTTP {resp.status_code}: {resp.text[:250]}")
                return resp.json()
            except SarvamQuotaExhaustedError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                raise SarvamAPIError(f"Sarvam network/timeout error: {exc}") from exc

        raise SarvamAPIError(f"Sarvam request failed: {last_exc}")

    # ------------------------------------------------------------------
    # 1. SAARAS V4 — Speech-to-Text
    # ------------------------------------------------------------------
    def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "voice.wav",
        mode: str = "transcribe",
        language_code: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transcribe/transliterate/translate citizen speech via Saaras v4.
        Voice bytes are handled strictly in memory (0s disk retention).
        """
        if not audio_bytes:
            raise ValueError("Audio input is empty.")
        if len(audio_bytes) > settings.MAX_AUDIO_SIZE_BYTES:
            raise ValueError("Audio file exceeds maximum size limit.")
        ext = Path(filename or "voice.wav").suffix.lower() or ".wav"
        if ext not in settings.ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio format '{ext}'.")

        allowed_modes = {"transcribe", "translate", "verbatim", "translit", "codemix"}
        safe_mode = mode if mode in allowed_modes else "transcribe"

        if not self.is_configured:
            self._log_usage("saaras_v4", "fallback", "SARVAM_API_KEY missing")
            return {
                "available": False,
                "provider_mode": "offline_fallback",
                "model": settings.SARVAM_STT_MODEL,
                "mode": safe_mode,
                "transcript": "",
                "language_code": language_code or "unknown",
                "message": (
                    "SARVAM_API_KEY is not configured. Live voice transcription requires Sarvam Saaras v4; "
                    "please type or paste your complaint text below."
                ),
            }

        form_data: Dict[str, Any] = {
            "model": settings.SARVAM_STT_MODEL,
            "mode": safe_mode,
            "keyterms": ",".join(ROAD_KEYTERMS[:20]),
        }
        if language_code and language_code != "auto":
            form_data["language_code"] = language_code
        if prompt:
            form_data["prompt"] = prompt[:300]

        try:
            res = self._request_with_retry(
                "POST",
                "/speech-to-text",
                data=form_data,
                files={"file": (Path(filename).name, audio_bytes, "audio/wav")},
            )
            self._usage_stats["stt_calls"] += 1
            self._log_usage("saaras_v4", "ok", f"mode={safe_mode}")
            return {
                "available": True,
                "provider_mode": "sarvam_live",
                "model": settings.SARVAM_STT_MODEL,
                "mode": safe_mode,
                "request_id": res.get("request_id"),
                "transcript": res.get("transcript", ""),
                "language_code": res.get("language_code") or language_code or "hi-IN",
            }
        except SarvamAPIError as exc:
            self._usage_stats["errors"] += 1
            self._log_usage("saaras_v4", "error", str(exc))
            return {
                "available": False,
                "provider_mode": "error_fallback",
                "model": settings.SARVAM_STT_MODEL,
                "mode": safe_mode,
                "transcript": "",
                "language_code": language_code or "unknown",
                "message": str(exc),
            }

    # ------------------------------------------------------------------
    # 2. SARVAM TRANSLATE v1 / MAYURA v1 — Cached & Term-Preserving
    # ------------------------------------------------------------------
    @staticmethod
    def _protect_road_terms(text: str) -> Tuple[str, Dict[str, str]]:
        tokens: Dict[str, str] = {}

        def _repl(match: re.Match[str]) -> str:
            key = f"__RTERM{len(tokens)}__"
            tokens[key] = match.group(0)
            return key

        return PRESERVE_TERM_PATTERN.sub(_repl, text), tokens

    @staticmethod
    def _restore_road_terms(text: str, tokens: Dict[str, str]) -> str:
        out = text
        for key, orig in tokens.items():
            out = out.replace(key, orig)
        return out

    def translate_text(
        self,
        text: str,
        source_language_code: str,
        target_language_code: str,
        colloquial: bool = False,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Translate text while preserving road IDs, codes, and numerical quantities."""
        cleaned = (text or "").strip()
        if not cleaned or source_language_code == target_language_code:
            return {
                "available": True,
                "provider_mode": "identity",
                "translated_text": cleaned,
                "source_language_code": source_language_code,
                "target_language_code": target_language_code,
                "from_cache": False,
            }

        model_name = "mayura:v1" if colloquial else settings.SARVAM_TRANSLATE_MODEL
        cache_key = hashlib.md5(
            f"{model_name}:{source_language_code}:{target_language_code}:{cleaned}".encode("utf-8")
        ).hexdigest()
        cache_file = settings.SARVAM_CACHE_DIR / f"tr_{cache_key}.json"

        if use_cache and cache_file.exists():
            self._usage_stats["translate_cache_hits"] += 1
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached

        if not self.is_configured:
            return {
                "available": False,
                "provider_mode": "offline_fallback",
                "translated_text": cleaned,
                "source_language_code": source_language_code,
                "target_language_code": target_language_code,
                "from_cache": False,
                "message": "SARVAM_API_KEY missing; returning source text unchanged.",
            }

        protected_text, term_map = self._protect_road_terms(cleaned)
        payload = {
            "input": protected_text[:2000],
            "source_language_code": source_language_code,
            "target_language_code": target_language_code,
            "model": model_name,
            "mode": "code-mixed" if colloquial else "formal",
            "numerals_format": "international",
        }
        try:
            res = self._request_with_retry("POST", "/translate", json_body=payload)
            self._usage_stats["translate_calls"] += 1
            translated = self._restore_road_terms(res.get("translated_text", cleaned), term_map)
            out = {
                "available": True,
                "provider_mode": "sarvam_live",
                "model": model_name,
                "request_id": res.get("request_id"),
                "translated_text": translated,
                "source_language_code": res.get("source_language_code") or source_language_code,
                "target_language_code": target_language_code,
                "from_cache": False,
            }
            cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            self._log_usage("sarvam_translate", "ok", f"{source_language_code}->{target_language_code}")
            return out
        except SarvamAPIError as exc:
            self._usage_stats["errors"] += 1
            self._log_usage("sarvam_translate", "error", str(exc))
            return {
                "available": False,
                "provider_mode": "error_fallback",
                "translated_text": cleaned,
                "source_language_code": source_language_code,
                "target_language_code": target_language_code,
                "from_cache": False,
                "message": str(exc),
            }

    # ------------------------------------------------------------------
    # 3. BULBUL V4 FLASH — Text-to-Speech
    # ------------------------------------------------------------------
    def text_to_speech(
        self,
        text: str,
        target_language_code: str = "hi-IN",
        speaker: str = "shubh",
        pace: float = 1.0,
    ) -> Dict[str, Any]:
        """Synthesize spoken voice confirmation/advisory via Bulbul v4 Flash."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("TTS text cannot be empty.")

        if target_language_code not in BULBUL_TTS_LANGUAGES:
            return {
                "available": False,
                "tts_supported": False,
                "provider_mode": "text_only_fallback",
                "target_language_code": target_language_code,
                "audio_base64": None,
                "text": cleaned,
                "message": (
                    f"Bulbul TTS supports 11 languages ({', '.join(sorted(BULBUL_TTS_LANGUAGES))}). "
                    f"Providing translated text response for '{target_language_code}'."
                ),
            }

        if not self.is_configured:
            return {
                "available": False,
                "tts_supported": True,
                "provider_mode": "offline_fallback",
                "target_language_code": target_language_code,
                "audio_base64": None,
                "text": cleaned,
                "message": "SARVAM_API_KEY not configured; displaying text confirmation instead of live audio.",
            }

        safe_speaker = speaker if speaker in BULBUL_SPEAKERS else "shubh"
        payload = {
            "text": cleaned[:2500],
            "target_language_code": target_language_code,
            "speaker": safe_speaker,
            "model": settings.SARVAM_TTS_MODEL,
            "pace": max(0.5, min(2.0, float(pace))),
            "pitch": 0.0,
            "loudness": 1.0,
            "speech_sample_rate": 22050,
            "enable_preprocessing": True,
        }
        try:
            res = self._request_with_retry("POST", "/text-to-speech", json_body=payload)
            self._usage_stats["tts_calls"] += 1
            audios = res.get("audios", [])
            self._log_usage("bulbul_v4_flash", "ok", f"lang={target_language_code}, speaker={safe_speaker}")
            return {
                "available": bool(audios),
                "tts_supported": True,
                "provider_mode": "sarvam_live",
                "model": settings.SARVAM_TTS_MODEL,
                "speaker": safe_speaker,
                "target_language_code": target_language_code,
                "request_id": res.get("request_id"),
                "audio_base64": audios[0] if audios else None,
                "text": cleaned,
            }
        except SarvamAPIError as exc:
            self._usage_stats["errors"] += 1
            self._log_usage("bulbul_v4_flash", "error", str(exc))
            return {
                "available": False,
                "tts_supported": True,
                "provider_mode": "error_fallback",
                "target_language_code": target_language_code,
                "audio_base64": None,
                "text": cleaned,
                "message": str(exc),
            }

    # ------------------------------------------------------------------
    # 4. SARVAM 105B — Chat Completions (Grounded Multilingual Reasoning)
    # ------------------------------------------------------------------
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.15,
        max_tokens: int = 700,
    ) -> Dict[str, Any]:
        """Call Sarvam 105B Chat Completions v2 endpoint."""
        if not self.is_configured:
            return {
                "available": False,
                "provider_mode": "offline_fallback",
                "content": "",
                "message": "SARVAM_API_KEY not configured.",
            }

        payload = {
            "model": settings.SARVAM_LLM_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.9,
            "stream": False,
        }
        try:
            res = self._request_with_retry(
                "POST",
                "/v2/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json_body=payload,
            )
            self._usage_stats["llm_calls"] += 1
            content = res.get("choices", [{}])[0].get("message", {}).get("content", "")
            self._log_usage("sarvam_105b", "ok", f"tokens={res.get('usage', {}).get('total_tokens', 0)}")
            return {
                "available": True,
                "provider_mode": "sarvam_live",
                "model": settings.SARVAM_LLM_MODEL,
                "content": content,
                "usage": res.get("usage", {}),
            }
        except SarvamAPIError as exc:
            self._usage_stats["errors"] += 1
            self._log_usage("sarvam_105b", "error", str(exc))
            return {
                "available": False,
                "provider_mode": "error_fallback",
                "content": "",
                "message": str(exc),
            }

    # ------------------------------------------------------------------
    # 5. SARVAM VISION — Scanned Inspection Document OCR (/doc-ai/v1)
    # ------------------------------------------------------------------
    def parse_inspection_document(
        self,
        file_bytes: bytes,
        filename: str,
        language_code: str = "en-IN",
    ) -> Dict[str, Any]:
        """
        Parse scanned road inspection documents & government maintenance reports
        via Sarvam Document Intelligence (`/doc-ai/v1/job/parse`).

        NOTE: Strictly for document OCR — NOT for road-surface hazard object detection.
        """
        if not file_bytes:
            raise ValueError("Document file is empty.")
        ext = Path(filename or "").suffix.lower()
        if ext not in (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".docx"):
            raise ValueError(f"Unsupported document format '{ext}' for Sarvam Vision OCR.")

        if not self.is_configured:
            return {
                "available": False,
                "provider_mode": "offline_fallback",
                "scope_disclaimer": "Sarvam Vision Document AI parses scanned inspection PDFs/reports only — never used for road-image pothole detection.",
                "extracted_markdown": "",
                "message": "SARVAM_API_KEY not configured; live Sarvam Vision Document OCR unavailable.",
            }

        try:
            res = self._request_with_retry(
                "POST",
                "/doc-ai/v1/job/parse",
                data={"language": language_code, "output_format": "md"},
                files={"file": (Path(filename).name, file_bytes)},
            )
            self._usage_stats["vision_doc_calls"] += 1
            job_id = res.get("job_id")
            self._log_usage("sarvam_vision_doc_ai", "ok", f"job_id={job_id}")
            return {
                "available": True,
                "provider_mode": "sarvam_live",
                "job_id": job_id,
                "job_state": res.get("job_state", "pending"),
                "scope_disclaimer": "Sarvam Vision Document AI parses scanned inspection documents only — NOT road-image object detection.",
                "raw_response": res,
            }
        except SarvamAPIError as exc:
            self._usage_stats["errors"] += 1
            self._log_usage("sarvam_vision_doc_ai", "error", str(exc))
            return {
                "available": False,
                "provider_mode": "error_fallback",
                "scope_disclaimer": "Sarvam Vision Document AI parses scanned inspection documents only.",
                "extracted_markdown": "",
                "message": str(exc),
            }
