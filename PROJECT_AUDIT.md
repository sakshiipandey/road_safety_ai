# ROADGUARD AI — Complete Project Audit (`v1.0` Baseline)

**Audit Date:** 2026-12-17  
**Auditor Role:** Senior AI/ML, Geospatial, Computer Vision & Full-Stack Architecture Review  
**Scope:** Full audit of `c:\Users\Sunrise Computer\OneDrive\Desktop\hacakthon\ROAD_AI` prior to ROADGUARD AI 2.0 transformation.

---

## 1. Existing Architecture & Module Inventory

| Layer | Files Audited | Current Purpose | Status |
| :--- | :--- | :--- | :--- |
| **Config & Entry** | `config.py`, `app.py`, `run_roadguard.ps1` | Env config, Streamlit 10-page app shell | Working |
| **Backend API** | `backend/main.py`, `backend/api/routes.py`, `backend/schemas/models.py`, `backend/authentication/auth.py`, `backend/services/road_service.py`, `backend/services/rate_limiter.py` | FastAPI REST service, HS256 JWT, RBAC, sliding-window rate limiter | Working; needs schema migrations, inspection task routes, SafeRoute, Copilot, Severity & Hotspot endpoints |
| **Database** | `database/connection.py`, `database/models.py`, `database/init_db.py` | 8 SQLite tables (`users`, `road_segments`, `hazard_reports`, `risk_assessments`, `weather_observations`, `road_images`, `intervention_scenarios`, `model_versions`) | Working; lacks versioned DB migrations (`schema_migrations`), `inspection_tasks`, and `accident_records` |
| **Intelligence** | `intelligence/risk_engine.py`, `intelligence/speed_advisory.py`, `intelligence/intervention_simulator.py`, `intelligence/prioritization.py` | Rule-based + hybrid risk, speed advisory, 6-intervention simulator, 5-factor prioritization | Working; missing SafeRoute AI, Weather-Aware Risk module, Copilot RAG, and 7-intervention cost-range upgrade |
| **ML & XAI** | `ml/data_ingestion/*`, `ml/feature_engineering/features.py`, `ml/preprocessing/pipeline.py`, `ml/training/train.py`, `ml/evaluation/evaluate.py`, `ml/explainability/explainer.py`, `ml/inference/predictor.py` | Benchmarks LogisticRegression, RandomForest, GradientBoosting, XGBoost on `synthetic_dev_road_segments.csv` (`n=1500`); permutation importance & perturbation attribution | Working; missing LightGBM, PR-AUC, calibration, hyperparameter tuning, geographic/spatial CV, separate Accident Severity model, and Shapley computation when `shap` package is absent |
| **Computer Vision** | `computer_vision/preprocessing.py`, `computer_vision/detector.py`, `computer_vision/inference.py` | EXIF stripping + deterministic Non-AI Sobel/dark-pit/water-glare visual triage on images | Honest Non-AI triage; lacks YOLO/ONNX object detection pipeline, bounding-box severity classification, and video upload + frame extraction |
| **Geospatial & Integrations** | `geospatial/*.py`, `integrations/openstreetmap.py`, `integrations/open_meteo.py`, `integrations/external_data.py` | Haversine curvature/sinuosity, NetworkX junction density, PyDeck/Plotly maps, cached Overpass & Open-Meteo current weather | Working; lacks DBSCAN accident hotspot clustering, GeoJSON export, heatmap layers, high-risk junction identification, and Open-Meteo forecast separation |
| **Frontend** | `frontend/styles/theme.css`, `frontend/components/ui_components.py`, `frontend/pages/p01_*.py`–`p10_*.py` | 10-page Streamlit UI with custom navy/cyan theme | Working; needs upgrade to 11-page Smart Government Command Center (adding SafeRoute AI, Accident Severity Analytics, AI Safety Copilot, Accident Hotspot Map, Reports & Analytics) |
| **Tests** | `tests/test_*.py` (5 test files, 18 tests) | `unittest`-based unit & FastAPI `TestClient` tests | All 18 tests passing |

---

## 2. Detailed Findings: Gaps, Bugs, Dependencies & Scientific Integrity

### A. Runtime Environment & Dependency Audit
Inspection of the active Python 3.14 environment revealed:
- **Installed:** `scikit-learn 1.7.2`, `xgboost 3.4.1`, `torch 2.13.0+cpu`, `torchvision 0.28.0+cpu`, `onnxruntime 1.30.0`, `pydeck 0.9.3`, `plotly 6.9.0`, `networkx 3.6.1`, `fastapi 0.141.1`, `uvicorn 0.51.0`, `streamlit 1.59.2`, `chromadb 1.5.9`, `sentence-transformers 6.0.1`, `groq 0.37.1`, `openai 3.13.0`, `pillow 12.3.0`, `scipy 1.18.0`, `pandas 2.3.3`, `numpy 2.5.1`.
- **Not Installed in Current Environment:** `lightgbm`, `shap`, `ultralytics`, `cv2` (`opencv-python-headless`), `geopandas`, `osmnx`, `folium`, `streamlit_folium`, `shapely`, `sqlalchemy`, `pytest`.
- **Architectural Implication:** All upgraded v2.0 engines must support optional heavy libraries (`lightgbm`, `shap`, `ultralytics`, `cv2`, `geopandas`) gracefully when installed in cloud/full environments **while providing real, mathematically sound pure-Python/NumPy/Scikit-learn/PyTorch/ONNX/NetworkX execution paths in the local runtime** without crashing or faking results.

### B. ML & Evaluation Audit (`ml/training/train.py`)
1. **Verified Honest Baseline:** Current `ml/models/evaluation_results.json` reports real metrics on the synthetic benchmark (`n=1500`, 80/20 stratified split): `LogisticRegression` achieved Test F1-Macro `0.8247`, ROC-AUC `0.9566`, CV F1-Macro `0.7873 ± 0.0207`.
2. **Identified Gaps:**
   - No `PR-AUC` (`average_precision_score`), probability calibration (`CalibratedClassifierCV` / Brier score), or hyperparameter search (`RandomizedSearchCV`).
   - No `LightGBM` (or `HistGradientBoostingClassifier` native fallback when `lightgbm` is absent).
   - Random `train_test_split` / `StratifiedKFold` only—no **spatial/corridor-grouped cross-validation** (`StratifiedGroupKFold`) to check generalization across distinct geographic regions.
   - No **Accident Severity Prediction** model (`Phase 2.5`) separate from accident/infrastructure risk tier.

### C. Computer Vision Audit (`computer_vision/detector.py`)
- Confirmed **no fake AI predictions**: `_run_non_ai_visual_inspection` explicitly sets `is_ai_model = False` and uses Sobel gradients, local dark-anomaly filtering, and specular color variance.
- **Identified Gaps:** No YOLO (`ultralytics` / ONNX YOLO) object detection pipeline, no bounding-box per-hazard confidence + severity classification output schema, and no video upload + frame extraction pipeline.

### D. Geospatial & Weather Audit
- **Geospatial:** `geospatial/road_network.py` computes curvature and intersection density, but lacks **DBSCAN hotspot spatial clustering**, **GeoJSON FeatureCollection export**, **geographic risk heatmaps**, and **high-risk junction identification**.
- **Weather:** `integrations/open_meteo.py` mixes `current` and `hourly[0]` without distinguishing current weather observations from short-range forecasts or generating combined infrastructure-weather advisories.

### E. Security & Reliability Audit
- `backend/authentication/auth.py` uses HS256 JWT + `bcrypt` hashing cleanly; `config.py` includes a dev fallback `SECRET_KEY` (acceptable for local dev if warned in logs when `ENVIRONMENT=production`).
- `database/models.py` uses `CREATE TABLE IF NOT EXISTS`, which cannot add columns or new tables cleanly in-place without an explicit versioned migration runner.
- `frontend/pages/*` imports `backend.services.road_service` directly rather than documenting/supporting decoupled REST API calls; business logic is properly separated from `app.py` already, and should remain modular.
