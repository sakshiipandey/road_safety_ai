# ROADGUARD AI (Version 1.0) — Competition Idea Submission Document

## 1. Project Introduction
**Project Name:** ROADGUARD AI (Version 1.0)  
**Full Title:** Intelligent Road Infrastructure Risk Prediction and Preventive Safety Intelligence System  
**Tagline:** *Predict. Explain. Prioritize. Prevent.*  
**Competition:** Road Safety Hackathon 2027  
**Selected Theme:** Safer Speeds on Rural Roads and Highways  

## 2. Problem Definition & Evidence
Rural roads and regional highways suffer severe crash exposure caused by speed-geometry mismatches on sharp curves, degraded road surfaces, inadequate warning signage, poor nighttime illumination, and monsoon fog or waterlogging. Macro-level MoRTH reports highlight that highways carry a disproportionate share of road fatalities and over-speeding is the most frequently cited aggregate factor. Yet conventional road-safety workflows rely on reactive post-crash reporting rather than proactive, segment-level infrastructure risk intelligence.

## 3. Target Users
- **Highway & Rural Public Works Engineers / Road Safety Authorities:** Prioritize inspections, verify hazard reports, and evaluate intervention scenarios.
- **Safety Analysts & Planners:** Assess segment risk profiles, explain risk drivers, and audit data coverage gaps.
- **Road Users & Commuters:** Receive non-binding contextual speed advisories and submit privacy-safe hazard observations.

## 4. Proposed Solution & Novelty
ROADGUARD AI (v1.0) unifies **six interconnected intelligence engines** inside a smart-city command center:
1. **Multi-Factor Road Risk Engine** (Transparent rule-based heuristic + supervised ML prototype).
2. **Geospatial Road Digital Twin** (OpenStreetMap geometry + curvature/sinuosity + Open-Meteo weather).
3. **Computer Vision Road Hazard Lab** (EXIF-stripped upload validation + honest visual triage with human confirmation).
4. **Explainable AI Layer** (Hold-out permutation importance, SHAP/sensitivity local attribution, missingness & uncertainty reporting).
5. **What-If Intervention Simulator** (Hypothetical before/after engineering scenario sensitivity with cost tiers & feasibility).
6. **Road Safety Action Prioritization** (Multi-criteria ranking combining risk, verified evidence, infrastructure deficit, feasibility, and data confidence).

## 5. Technical Architecture & Methodology
- **Frontend:** Custom-styled Streamlit Command Center (10 pages, Plotly analytics, PyDeck 3D/OpenStreetMap digital twin).
- **Backend & Security:** FastAPI REST API, HS256 JWT authentication, bcrypt hashing, Role-Based Access Control (`public`, `analyst`, `admin`), rate limiting, SQLite relational schema (8 tables).
- **ML Pipeline:** Leak-free `scikit-learn` `ColumnTransformer` + `RoadFeatureEngineer`, 5-fold `StratifiedKFold` CV comparing Logistic Regression, Random Forest, Gradient Boosting, and XGBoost on clearly labelled synthetic development benchmarks.

## 6. Road Safety Impact, Feasibility & Limitations
- **Impact:** Accelerates identification of dangerous rural curves and unlit approaches before crashes cluster, while supporting quick-win signage and speed-management interventions.
- **Feasibility:** Built on open geospatial/weather data (OSM, Open-Meteo) and lightweight Python/SQLite/FastAPI stack suitable for district deployment.
- **Limitations:** Decision-support prototype only—does not generate calibrated accident probabilities, legally binding speed limits, or live vehicle speed telemetry; supervised ML awaits verified segment-level crash logs for local calibration.

## 7. References
- Ministry of Road Transport and Highways (MoRTH), *Road Accidents in India* Annual Statistical Summaries.
- OpenStreetMap Contributors (ODbL 1.0) & Overpass API.
- Open-Meteo Weather API (CC BY 4.0).
- Scikit-learn, XGBoost, SHAP, PyDeck, FastAPI, Streamlit Open-Source Ecosystems.
