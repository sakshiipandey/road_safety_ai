# ROADGUARD AI (Version 1.0)

**Intelligent Road Infrastructure Risk Prediction and Preventive Safety Intelligence System**

> **Tagline:** Predict. Explain. Prioritize. Prevent.  
> **Competition:** Road Safety Hackathon 2027  
> **Selected Theme:** Safer Speeds on Rural Roads and Highways  

ROADGUARD AI (v1.0) is a modular, explainable road-safety decision-support platform combining multi-factor infrastructure risk intelligence, a geospatial road digital twin, privacy-safe computer vision visual triage, context-aware speed safety advisories, a what-if engineering intervention simulator, and multi-criteria authority prioritization.

> **Scientific Positioning:** ROADGUARD AI v1.0 is a preventive engineering and advisory decision-support prototype—not an autonomous traffic enforcement system or a statistically calibrated crash-probability oracle.

---

## Core Innovation: Six Interconnected Intelligence Engines

1. **Multi-Factor Road Risk Intelligence Engine** ([`intelligence/risk_engine.py`](intelligence/risk_engine.py)): Hybrid rule-based heuristic index (0–100) + supervised ML classifier with data-completeness and confidence scoring.
2. **Geospatial Road Digital Twin** ([`geospatial/road_network.py`](geospatial/road_network.py), [`geospatial/visualization.py`](geospatial/visualization.py)): OpenStreetMap geometry integration with disk caching, Haversine/curvature/sinuosity extraction, intersection density estimation, Open-Meteo weather fusion, and interactive PyDeck/Plotly maps.
3. **Computer Vision Road Hazard Lab** ([`computer_vision/detector.py`](computer_vision/detector.py)): Validates uploads, strips EXIF/GPS metadata, and provides a clearly labelled Non-AI Heuristic Visual Inspection workflow (with support for custom PyTorch checkpoints) requiring human review before saving observations.
4. **Explainable AI & Risk Transparency** ([`ml/explainability/explainer.py`](ml/explainability/explainer.py)): Hold-out permutation importance, SHAP integration (when installed) / baseline-perturbation local attribution, missing-attribute reporting, and explicit limitations.
5. **What-If Intervention Simulator** ([`intelligence/intervention_simulator.py`](intelligence/intervention_simulator.py)): Hypothetical before/after engineering scenario sensitivity comparison with documented cost tiers and feasibility.
6. **Road Safety Action Prioritization** ([`intelligence/prioritization.py`](intelligence/prioritization.py)): Composite multi-criteria inspection queue combining risk index, verified hazard evidence, infrastructure deficit, quick-win feasibility, and data confidence.

---

## Installation & Execution

### 1. Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Train & Evaluate Supervised ML Pipeline
```bash
python -m ml.training.train
```

### 3. Initialize Database & Seed Sample Rural/Highway Corridors
```bash
python -m database.init_db
```

### 4. Launch FastAPI Backend & Streamlit Command Center
```bash
# Terminal 1 — FastAPI REST Service (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Command Center (http://localhost:8501)
streamlit run app.py
```

### 5. Run Automated Tests
```bash
python -m unittest discover -s tests -p "test_*.py" -v
# or with pytest:
pytest -v
```

---

## Demo Accounts (Local Hackathon Prototype)
| Role | Username | Password | Capabilities |
| :--- | :--- | :--- | :--- |
| Administrator | `admin` | `Admin@RoadGuard1!` | Full corridor sync, hazard verification, scenario saving |
| Safety Analyst | `analyst` | `Analyst@RoadGuard1!` | Corridor creation, hazard review/verification, scenario saving |
| Public User | `citizen` | `Citizen@RoadGuard1!` | Risk assessment, speed advisory, hazard reporting |

---

## Documentation Index
- [Architecture](docs/architecture.md)
- [AI/ML & Risk Methodology](docs/methodology.md)
- [Dataset Documentation](data/metadata/dataset_documentation.md)
- [Model Evaluation Report](docs/model_evaluation.md)
- [Scientific Limitations](docs/limitations.md)
- [Deployment Guide](docs/deployment.md)
- [Idea Submission](docs/submission/idea_submission.md)
- [Pitch Deck (10 Slides)](docs/submission/pitch_deck.md)
- [2-Minute Demo Script](docs/submission/demo_script.md)
