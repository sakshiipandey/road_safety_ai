# ROADGUARD AI 2.0

**Explainable, Geospatially Intelligent Road Safety & Preventive Infrastructure Management Ecosystem**

> **Tagline:** Predict. Explain. Route. Prioritize. Prevent.  
> **Competition:** Road Safety Hackathon 2027  
> **Theme:** Safer Speeds on Rural Roads and Highways  

ROADGUARD AI 2.0 upgrades the initial decision-support prototype into a full-stack preventive road safety ecosystem featuring:
- **Predictive Road Risk Engine** (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `XGBoost`, optional `LightGBM`) with hyperparameter tuning, Brier-checked calibration, PR-AUC, ROC-AUC, and **Spatial Group CV** (`StratifiedGroupKFold`).
- **Separate Accident Severity Model** (`Minor`, `Serious`, `Fatal`) strictly distinguished from crash likelihood.
- **Real-Time Road Hazard Detection Lab** supporting image & video uploads, frame extraction, YOLO/ONNX object detection interface, and an honest Non-AI heuristic bounding-box triage fallback when custom YOLO weights are not loaded.
- **Geospatial Accident Hotspot Intelligence** using Haversine `DBSCAN`, high-risk junction screening, PyDeck `HeatmapLayer`, and GeoJSON export.
- **Weather-Aware Risk Intelligence** via Open-Meteo distinguishing `CURRENT_OBSERVATION` from `FORECAST` 24-hour trends.
- **SafeRoute AI** computing **Fastest**, **Safest Available**, and **Balanced** routes over a risk-weighted `NetworkX` corridor graph.
- **AI Road Safety Copilot (RAG)** grounded strictly in live SQLite records, XAI attributions, and simulation tools.
- **Smart Intervention Simulator** across 7 infrastructure & speed-management levers with estimated cost ranges and explicit hypothetical disclaimers.
- **11-Page Smart Government Command Center** with role-based inspection task assignment, hazard verification, and CSV/JSON/Markdown report downloads.

> **Scientific Integrity Notice:** ROADGUARD AI 2.0 is a preventive decision-support platform—not an autonomous enforcement tool or statistically calibrated crash-probability oracle. All synthetic development benchmarks and demo accident logs are explicitly labelled.

---

## Installation & Execution

### 1. Environment Setup
```bash
git clone https://github.com/sakshiipandey/road_safety_ai.git
cd road_safety_ai
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Train Risk & Severity ML Models + Initialize Database
```bash
python -m ml.training.train
python -m ml.training.train_severity
python -m database.init_db
```

### 3. Launch Backend API & Command Center UI
```powershell
# Option A: One-command Windows launcher
.\run_roadguard.ps1

# Option B: Two separate terminals
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python -m streamlit run app.py
```
- FastAPI Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`
- Streamlit Command Center: `http://localhost:8501`

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Demo Accounts (Local Prototype)
| Role | Username | Password | Permissions |
| :--- | :--- | :--- | :--- |
| Administrator | `admin` | `Admin@RoadGuard1!` | Full corridor sync, hazard verification, task assignment, scenario saving |
| Safety Analyst | `analyst` | `Analyst@RoadGuard1!` | Corridor creation, hazard verification, inspection tasks, scenario saving |
| Public User | `citizen` | `Citizen@RoadGuard1!` | Risk/severity assessment, SafeRoute AI, speed advisory, hazard reporting |

---

## Documentation Suite
- [Project Audit (v1.0 -> v2.0)](PROJECT_AUDIT.md)
- [Technical Roadmap](TECHNICAL_ROADMAP.md)
- [Feature Implementation Status](FEATURE_IMPLEMENTATION_STATUS.md)
- [System Architecture](docs/architecture.md)
- [AI/ML & Geospatial Methodology](docs/methodology.md)
- [Dataset Documentation](data/metadata/dataset_documentation.md)
- [Model Evaluation Report](docs/model_evaluation.md)
- [Scientific Limitations](docs/limitations.md)
- [Deployment Guide](docs/deployment.md)
- [Idea Submission & Innovation Brief](docs/submission/idea_submission.md)
- [10-Slide Pitch Deck](docs/submission/pitch_deck.md)
- [2-Minute Demo Script](docs/submission/demo_script.md)
- [5-Minute Technical Presentation](docs/submission/presentation_5min.md)
