# ROADGUARD AI 2.0 — Technical Transformation Roadmap

**Goal:** Upgrade ROADGUARD AI v1.0 into **ROADGUARD AI 2.0** incrementally while preserving all existing working modules, backward-compatible APIs, and strict scientific integrity.

---

## Incremental Execution Plan

| Phase | Target Modules | Key Engineering Deliverables |
| :--- | :--- | :--- |
| **1. Audit & Baseline** | `PROJECT_AUDIT.md`, `TECHNICAL_ROADMAP.md`, `FEATURE_IMPLEMENTATION_STATUS.md` | Complete file/dependency audit, gap analysis, and baseline test verification. |
| **2. Database Migrations & Data Engineering** | `database/migrations.py`, `database/models.py`, `database/init_db.py`, `data/metadata/dataset_documentation.md` | Versioned SQLite migrations (`schema_migrations`), `inspection_tasks` & `accident_records` tables, documented datasets, geographic cluster IDs to prevent spatial leakage. |
| **3. Advanced Predictive Risk & Severity ML + XAI** | `ml/training/train.py`, `ml/training/train_severity.py`, `ml/evaluation/evaluate.py`, `ml/explainability/explainer.py`, `ml/inference/predictor.py` | Add LightGBM (+ HistGradientBoosting fallback), hyperparameter tuning, probability calibration + Brier score, PR-AUC, StratifiedGroupKFold spatial validation, separate **Accident Severity** model, and exact Shapley / SHAP global+local explanations ("WHY is this road risky?"). |
| **4. Computer Vision Upgrade (YOLO + Video)** | `computer_vision/detector.py`, `computer_vision/video_processor.py`, `computer_vision/inference.py` | Unified YOLO (`ultralytics` / ONNX Runtime) + honest heuristic fallback detector, bounding boxes, severity tags, video upload & frame sampling, human verification workflow. |
| **5. Geospatial Hotspots & Weather Intelligence** | `geospatial/hotspots.py`, `geospatial/visualization.py`, `integrations/open_meteo.py`, `intelligence/weather_risk.py` | Haversine DBSCAN hotspot clustering, high-risk junction identification, GeoJSON export, PyDeck HeatmapLayer + GeoJsonLayer, Open-Meteo current vs 24h forecast separation & advisories. |
| **6. SafeRoute AI** | `intelligence/saferoute.py` | Multi-route NetworkX graph generator over regional corridor + OSM road networks returning **Fastest**, **Safest Available**, and **Balanced** routes with configurable risk cost, weather/incident/hazard exposure, safety score, and explanations. |
| **7. AI Road Safety Copilot (RAG)** | `intelligence/copilot_rag.py` | Grounded RAG assistant indexing live DB tables, model explanations, and documentation using vector/TF-IDF retrieval (+ optional Groq/OpenAI synthesis) with source citations and Evidence vs Recommendation separation. |
| **8. Smart Intervention Simulator & Prioritization** | `intelligence/intervention_simulator.py`, `intelligence/prioritization.py` | 7 infrastructure/operational interventions (including drainage & safety barriers), cost ranges, feasibility, multi-criteria prioritization, inspection task assignment, status updates, and downloadable CSV/JSON/Markdown reports. |
| **9. FastAPI Backend v2.0** | `backend/api/routes.py`, `backend/schemas/models.py`, `backend/services/road_service.py` | Backward-compatible v1 endpoints + new routes for hotspots, severity, SafeRoute, Copilot, inspection tasks, video/image detection, and report exports. |
| **10. Smart Government Command Center (11 Pages)** | `app.py`, `frontend/pages/p01_*.py`–`p11_*.py`, `frontend/components/ui_components.py`, `frontend/styles/theme.css` | 11 cohesive command-center views with KPI strip, interactive maps, charts, filters, and explicit demo/synthetic labels. |
| **11. Testing, Verification & Hackathon Docs** | `tests/test_*.py`, `README.md`, `docs/*` | Comprehensive unit, integration, API, ML, SafeRoute, Copilot, and frontend workflow tests; updated architecture, evaluation, dataset, limitations, deployment, 10-slide pitch, 2-min & 5-min presentation scripts. |
