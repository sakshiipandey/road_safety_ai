# ROADGUARD AI 3.0 — REST API & Security Documentation

## 1. Key REST Endpoints (`/api/v1`)
- **System:** `GET /health`
- **Auth & Users:** `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`, `GET /api/v1/users` *(Admin)*, `PATCH /api/v1/users/{user_id}` *(Admin)*
- **Sarvam Multilingual:** `GET /api/v1/multilingual/status`, `POST /api/v1/multilingual/stt`, `POST /api/v1/multilingual/translate`, `POST /api/v1/multilingual/tts`, `POST /api/v1/multilingual/parse-doc` *(Analyst/Admin)*
- **BhashaSetu Complaints:** `POST /api/v1/complaints/preview`, `POST /api/v1/complaints`, `GET /api/v1/complaints`, `GET /api/v1/complaints/{complaint_code}`, `PATCH /api/v1/complaints/{complaint_id}/status` *(Analyst/Admin)*
- **Geospatial & Weather:** `GET /api/v1/segments` (`state`, `district`, `city`, `risk_tier`), `GET /api/v1/hotspots`, `GET /api/v1/weather/risk/{segment_id}`, `POST /api/v1/segments/sync-osm` *(Analyst/Admin)*
- **AI Risk, Severity & CV:** `POST /api/v1/assess-risk`, `POST /api/v1/predict-severity`, `POST /api/v1/vision/analyze`, `POST /api/v1/vision/analyze-video`, `GET /api/v1/ml/status`
- **SafeRoute, Copilot & Authority:** `POST /api/v1/saferoute`, `POST /api/v1/copilot/query`, `POST /api/v1/simulate-intervention`, `GET /api/v1/prioritization`, `GET/POST/PATCH /api/v1/tasks`, `GET /api/v1/reports/export`

## 2. Security & Privacy Architecture
- **Authentication:** HS256 JWT tokens + `bcrypt` password hashing (`users.password_hash` stripped from all API responses).
- **RBAC:** Enforced via `require_roles("analyst", "admin")` and `require_roles("admin")`.
- **Upload Hygiene:** Extension/size checks + Pillow re-encoding strips all EXIF/GPS camera metadata before saving road photos.
- **Voice & GPS Privacy:** Raw voice audio is never persisted (`0s` retention); GPS coordinates in complaints are saved only when `location_consent=true`.
- **Rate Limiting & Sanitization:** Sliding-window per-IP rate limiting + Pydantic HTML escaping on user text inputs.
