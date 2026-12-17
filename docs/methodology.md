# ROADGUARD AI 2.0 — AI, Geospatial & Routing Methodology

## 1. Hybrid Road Risk & Separate Accident Severity ML
- **Rule-Based Heuristic Index (0–100):** Transparent scoring across Infrastructure, Environment, Traffic/Speed Context, and Location/Hazards.
- **Supervised Risk Pipeline (`ml/training/train.py`):** Leak-free `RoadFeatureEngineer` + `ColumnTransformer` evaluated via 5-fold `StratifiedKFold`, 5-fold `StratifiedGroupKFold` (`corridor_cluster` spatial validation), hyperparameter search (`RandomizedSearchCV`), `CalibratedClassifierCV`, ROC-AUC, PR-AUC, and Brier score.
- **Separate Accident Severity Model (`ml/training/train_severity.py`):** Predicts conditional crash outcome severity (`Minor`, `Serious`, `Fatal`) given impact/vehicle speed, lighting, heavy-vehicle & vulnerable-road-user involvement, and EMS response delay.

## 2. Real-Time Hazard Detection Pipeline (Image & Video)
- **Image & Video Processing:** Validates extensions/sizes, strips EXIF/GPS metadata, samples survey video frames (`cv2.VideoCapture` / `torchvision.io.read_video`), and invokes Ultralytics/ONNX YOLO when weights exist (`ml/models/roadguard_yolo.pt`), falling back transparently to Non-AI morphological region-proposal triage with bounding boxes and severity tags.

## 3. Geospatial Hotspots & SafeRoute AI
- **DBSCAN Spatial Clustering (`geospatial/hotspots.py`):** Haversine metric clustering (`eps_km`, `min_samples`), high-risk junction conflict index, and RFC 7946 GeoJSON export.
- **SafeRoute AI (`intelligence/saferoute.py`):** Weighted `NetworkX` path optimization balancing travel time against infrastructure risk, weather exposure, historical incident exposure, and active hazards to generate **Fastest**, **Safest Available**, and **Balanced** routes.

## 4. Explainable AI & Grounded RAG Copilot
- **XAI (`ml/explainability/explainer.py`):** Global permutation importance + SHAP / exact analytical Linear Shapley log-odds attribution vs safe highway baseline, missingness reporting, and plain-language *"WHY is this road risky?"* summary.
- **Copilot (`intelligence/copilot_rag.py`):** TF-IDF retrieval over live SQLite segments, hazards, tasks, and model reports (+ optional Groq/OpenAI synthesis over retrieved evidence only).
