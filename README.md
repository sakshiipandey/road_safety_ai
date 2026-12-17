# ROADGUARD AI 3.0
## India's First Multilingual AI-Powered Preventive Road Safety Intelligence Ecosystem

> **Tagline:** Predict. Explain. Speak. Route. Prioritize. Prevent.  
> **Competition:** Road Safety Hackathon 2027 | **Theme:** Safer Speeds on Indian Rural Roads and Highways  

ROADGUARD AI 3.0 transforms preventive road safety for India by uniting **Sarvam AI** Indian-language voice & reasoning intelligence (`saaras:v4`, `sarvam-translate:v1`, `bulbul:v4-flash`, `sarvam-105b`, `sarvam-vision`) with **Explainable ML Risk & Severity Models**, **YOLO/ONNX Road Vision**, **India Geospatial Hotspot Clustering**, **SafeRoute AI**, **Smart Intervention Simulation**, and a **13-Page Smart Government Command Center** (Light & Dark themes).

> **Scientific & Privacy Integrity:** ROADGUARD AI 3.0 strictly separates heuristic indices, synthetic ML benchmarks, and empirical crash logs; preserves zero raw voice retention (`0s`); strips image EXIF/GPS metadata; requires explicit GPS consent; and never auto-verifies citizen complaints.

---

## Key Capabilities
- **BhashaSetu — Speak Your Road Problem:** Citizens report potholes, missing streetlights, damaged signs, or waterlogging in 14 languages (Hindi, Hinglish, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Assamese, Urdu, English) via voice or text, receiving Complaint IDs and spoken Bulbul v4 Flash confirmations.
- **AI Voice-to-Action Lifecycle:** Transcribes speech (`saaras:v4`), extracts structured entities (`sarvam-105b`), checks spatial duplicates, captures optional photo triage, and tracks `Submitted -> Under Review -> Verified -> Assigned -> In Progress -> Resolved / Rejected`.
- **Indian Risk & Separate Severity ML + XAI:** Evaluates `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `XGBoost` (+ optional `LightGBM`) with `StratifiedKFold`, `StratifiedGroupKFold` spatial CV, calibration, ROC-AUC, PR-AUC, and Shapley *"WHY is this road risky?"* explanations.
- **India Geospatial Intelligence:** State/District/City filtering across multi-state Indian corridors, Haversine `DBSCAN` accident hotspots, complaint clustering, PyDeck heatmaps, and GeoJSON export.
- **SafeRoute AI:** NetworkX risk-weighted routing comparing **Fastest**, **Safest Available**, and **Balanced** routes.
- **Multilingual Authority Copilot (Sarvam 105B + RAG):** Grounded Hindi & English voice/text Q&A retrieving live database records with citations.
- **13-Page Smart Government Command Center:** Executive Dashboard, Indian Road Safety Map, Risk Prediction Lab, AI Road Vision, Multilingual Complaint Center (BhashaSetu), SafeRoute AI, AI Authority Copilot, Weather Intelligence, Intervention Simulator, Inspection Priority Center, Complaint Tracking, Analytics & Reports, and User Management.

---

## Quick Start
```powershell
# 1. Configure environment (optional: add SARVAM_API_KEY in .env; works offline via fallbacks too)
copy .env.example .env

# 2. Train Risk & Severity models + initialize/migrate SQLite DB
python -m ml.training.train
python -m ml.training.train_severity
python -m database.init_db

# 3. Launch FastAPI Backend + Streamlit Command Center
.\run_roadguard.ps1
```

## Testing
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## Complete Documentation
- [Project Audit](PROJECT_AUDIT.md) | [Roadmap](ROADMAP.md) | [System Architecture](SYSTEM_ARCHITECTURE.md) | [Implementation Status](IMPLEMENTATION_STATUS.md)
- [Sarvam AI Integration](docs/sarvam_integration.md) | [REST API & Security](docs/api_documentation.md) | [ML Evaluation](docs/model_evaluation.md) | [Methodology](docs/methodology.md)
- [Dataset Documentation](data/metadata/dataset_documentation.md) | [Limitations & Future Scope](docs/limitations.md) | [Deployment Guide](docs/deployment.md)
- [Pitch Deck](docs/submission/pitch_deck.md) | [2-Min Script](docs/submission/demo_script.md) | [5-Min Technical Pitch](docs/submission/presentation_5min.md) | [10-Min Demo](docs/submission/presentation_10min.md) | [20 Judge Q&As](docs/submission/judge_qa.md)
