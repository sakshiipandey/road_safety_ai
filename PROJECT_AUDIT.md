# ROADGUARD AI — Complete Existing Project Audit (v2.0 Baseline -> v3.0 Upgrade)

**Audit Date:** 2026-12-17  
**Scope:** Complete inspection of every Python module, ML pipeline, FastAPI endpoint, SQLite database table, geospatial engine, CV pipeline, and Streamlit frontend page in `c:\Users\Sunrise Computer\OneDrive\Desktop\hacakthon\ROAD_AI`.

---

## 1. Audited Working Functionality (To Preserve)
1. **Predictive Risk & Severity ML (`ml/training/train.py`, `ml/training/train_severity.py`):**
   - `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, and `XGBoost` benchmarked with `StratifiedKFold`, `StratifiedGroupKFold` spatial CV, `RandomizedSearchCV`, `CalibratedClassifierCV`, ROC-AUC, PR-AUC, and Brier score.
   - Strict separation between **Road Condition/Risk** (`Low`/`Medium`/`High`), **Severity** (`Minor`/`Serious`/`Fatal`), and heuristic score (`0–100`).
2. **Explainable AI (`ml/explainability/explainer.py`):**
   - Hold-out permutation importance, exact analytical Linear Shapley / perturbation attribution, safe-baseline comparison, missing-factor reporting, and *"WHY is this road risky?"* summaries.
3. **Computer Vision (`computer_vision/detector.py`, `video_processor.py`, `preprocessing.py`):**
   - EXIF/GPS metadata stripping, image/video validation, `ultralytics` / ONNX YOLO interface, and an honest Non-AI region-proposal heuristic fallback (`is_ai_model = False`).
4. **Geospatial, SafeRoute, Weather & Simulator (`geospatial/*`, `intelligence/*`, `integrations/*`):**
   - Haversine curvature/sinuosity, DBSCAN spatial clustering, GeoJSON export, Open-Meteo current vs 24h forecast separation, NetworkX SafeRoute AI, 7-lever Intervention Simulator, and multi-criteria Prioritization.
5. **FastAPI Backend & SQLite Migrations (`backend/*`, `database/*`):**
   - HS256 JWT auth, `bcrypt` hashing, RBAC (`public`, `analyst`, `admin`), rate limiting, versioned `schema_migrations`, `inspection_tasks`, `accident_records`, and 25 passing `unittest` tests.

---

## 2. Identified Gaps for ROADGUARD AI 3.0 (India Multilingual Ecosystem)

| Gap Area | Finding in v2.0 Codebase | Required v3.0 Transformation |
| :--- | :--- | :--- |
| **Multilingual Voice & LLM (Sarvam AI)** | No Sarvam AI integration exists (`SARVAM_API_KEY` absent from `config.py`). | Integrate **Saaras v4** (STT + translit + codemix + language detection), **Sarvam Translate v1 / Mayura v1**, **Bulbul v4 Flash** (TTS with speaker selection across 11 supported Indic/EN-IN codes), **Sarvam 105B** (Copilot + structured complaint understanding), and **Sarvam Vision** (`/doc-ai/v1` for scanned inspection documents). |
| **Citizen Interface (BhashaSetu)** | Citizen reporting is English-only text/form inside `p10_authority_center.py`. | Build **BhashaSetu — Speak Your Road Problem**: voice mic (`streamlit_mic_recorder`) + text input, 11+ Indian languages + Hinglish, live transcription, AI structured extraction, duplicate check, explicit GPS consent, photo triage, complaint ID & spoken Bulbul confirmation. |
| **Complaint Lifecycle** | `hazard_reports` only has `pending`/`verified`/`rejected`/`resolved`; no dedicated multi-step `Submitted -> Under Review -> Verified -> Assigned -> In Progress -> Resolved / Rejected` workflow or language metadata. | Add `complaints` table (with `complaint_code`, `language_code`, `original_text`, `english_text`, `category`, `location_consent`, `duplicate_of_id`, `status`, `before_image_id`, `after_image_id`, `voice_retained_seconds=0` ephemeral audio policy). |
| **India Geospatial Hierarchy** | Seeded segments only cover Karnataka (`region` text field). No State / District / City filtering. | Add `state`, `district`, `city` columns + multi-state Indian rural & highway corridors (Maharashtra, UP, Tamil Nadu, Rajasthan, Assam, Karnataka, West Bengal, Gujarat) with missing-OSM-tag transparency. |
| **Smart Government Command Center** | 11 pages in dark theme only; missing dedicated User Management, Complaint Tracking, Weather Intelligence, and Multilingual UI switching. | Upgrade to **13-Page Command Center** with Light & Dark theme toggle, live UI language selector, mobile-friendly BhashaSetu reporting, and Admin User Management. |
| **Privacy & Ephemeral Voice** | Image EXIF stripping exists, but no explicit GPS consent prompt or ephemeral voice deletion policy. | Require explicit GPS consent before storing coordinates and **never** persist raw voice recordings on disk (process in-memory -> discard immediately -> log retention=0s). |
| **Runtime Dependencies Audit** | `sarvamai`, `lightgbm`, `shap`, `ultralytics`, `cv2`, `geopandas`, `osmnx`, `folium`, `pytest` are not installed in the offline Python 3.14 runtime (`streamlit_mic_recorder`, `httpx`, `requests`, `torch`, `torchvision`, `xgboost`, `sklearn`, `networkx`, `pydeck`, `plotly` ARE installed). | Use direct `requests`/`httpx` REST integration for Sarvam AI (with retry, timeout, quota handling, caching, and graceful offline fallback), and maintain full offline compatibility. |
