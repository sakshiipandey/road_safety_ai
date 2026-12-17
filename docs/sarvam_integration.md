# ROADGUARD AI 3.0 — Sarvam AI Integration Documentation

Verified against official Sarvam AI documentation (`https://docs.sarvam.ai/`) and implemented in [`integrations/sarvam_ai.py`](../integrations/sarvam_ai.py) + [`intelligence/multilingual.py`](../intelligence/multilingual.py).

## 1. Integrated Sarvam Models & Endpoints
| Capability | Sarvam Model | REST Endpoint | Purpose in ROADGUARD AI 3.0 |
| :--- | :--- | :--- | :--- |
| **Speech-to-Text** | `saaras:v4` | `POST /speech-to-text` | Transcribe, transliterate (`translit`), code-mix (`codemix`), or translate citizen speech in Hindi, Hinglish, and regional Indian languages with road-domain `keyterms`. |
| **Translation** | `sarvam-translate:v1` / `mayura:v1` | `POST /translate` | Translate complaints, UI updates, and authority briefings while protecting road IDs (`NH-48`, `RG-NH48-001`) and numeric metrics. |
| **Text-to-Speech** | `bulbul:v4-flash` | `POST /text-to-speech` | Synthesize spoken complaint confirmations, weather/speed advisories, and Copilot replies across 11 supported Indic + `en-IN` codes with speaker selection. |
| **Multilingual LLM** | `sarvam-105b` | `POST /v2/chat/completions` | Structured JSON entity extraction from BhashaSetu complaints & grounded multilingual RAG Authority Copilot. |
| **Document OCR** | Sarvam Vision | `POST /doc-ai/v1/job/parse` | Parse scanned government road inspection PDFs & maintenance reports (never used as road-image object detection). |

## 2. Resilience, Caching & Privacy Controls
- **Zero Frontend Key Exposure:** `SARVAM_API_KEY` is read exclusively server-side via `config.settings`.
- **Disk Translation Cache:** Translations cache deterministically under `data/raw/sarvam_cache/` to minimize repeated API calls.
- **Rate Limiting & Retries:** Enforces `SARVAM_MAX_RPM`, timeouts (`SARVAM_TIMEOUT_SECONDS`), exponential backoff on `5xx`, and explicit HTTP `429` quota handling.
- **Ephemeral Audio Privacy:** Voice bytes are processed in-memory and discarded immediately (`voice_retained_seconds = 0`).
- **Graceful Offline Fallback:** When `SARVAM_API_KEY` is unset or unreachable, the platform remains 100% usable with deterministic multilingual keyword NLP, offline RAG synthesis, and text confirmations.
