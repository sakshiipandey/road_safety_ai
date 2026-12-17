# ROADGUARD AI (Version 1.0) — Pitch Deck (10 Slides)

## Slide 1: ROADGUARD AI (Version 1.0)
- **Intelligent Road Infrastructure Risk Prediction & Preventive Safety Intelligence System**
- *Predict. Explain. Prioritize. Prevent.*
- Theme: Safer Speeds on Rural Roads and Highways | Road Safety Hackathon 2027

## Slide 2: The Rural & Highway Safety Problem
- Sharp unlit curves, damaged pavement, missing signage, and monsoon fog combine dangerously with high posted speeds.
- MoRTH macro summaries highlight disproportionate highway fatality burden and speeding involvement.
- Current workflows are **reactive** (post-crash) rather than **preventive** (infrastructure-aware).

## Slide 3: Gaps in Existing Systems & Our Innovation
- Existing tools lack segment-level geospatial fusion, explainability, and hypothetical intervention testing.
- **ROADGUARD AI v1.0** bridges infrastructure geometry, weather, hazard reports, and transparent AI inside one decision-support platform.

## Slide 4: Six Interconnected Intelligence Engines
1. Multi-Factor Hybrid Risk Engine
2. Geospatial Road Digital Twin
3. Computer Vision Hazard Visual Triage
4. Explainable AI & Risk Transparency
5. What-If Intervention Simulator
6. Multi-Criteria Action Prioritization

## Slide 5: Technical Architecture
- **UI:** Streamlit Command Center (10 modules, Plotly + PyDeck).
- **API:** FastAPI + JWT HS256 + bcrypt + RBAC + Rate Limiting.
- **Data:** 8-table SQLite relational DB + OSM Overpass & Open-Meteo disk caching.

## Slide 6: AI/ML & Geospatial Methodology
- Geometry extraction: Haversine length, bearing-change curvature index, sinuosity, NetworkX intersection density.
- Leak-free `sklearn` pipelines, `StratifiedKFold` CV across Logistic Regression, Random Forest, Gradient Boosting, and XGBoost (clearly labelled synthetic benchmark).

## Slide 7: Working Prototype Highlights
- Live 8-corridor rural/highway digital twin (`RG-NH48-001`, `RG-NH75-007`, etc.).
- Real-time contextual speed safety advisory (non-binding) & EXIF-stripped image triage reporting.

## Slide 8: Intervention Simulator & Explainable AI
- Every score exposes top risk drivers, missing inputs, data completeness %, and limitations.
- Authorities test quick-win signage, lighting, resurfacing, and speed-management scenarios side-by-side before allocating budgets.

## Slide 9: Impact, Feasibility & Scientific Honesty
- **Impact:** Faster inspection triage & proactive speed safety on rural corridors.
- **Feasibility:** Open-data compatible, modular, deployable on standard cloud/district servers.
- **Honesty:** Clearly distinguishes heuristic scores, non-AI visual triage, and non-causal scenario sensitivity from empirical crash probabilities.

## Slide 10: Future Scope & Conclusion
- **Next Steps:** Partner with state PWD/transport departments for verified segment-level crash logs, train dedicated road-hazard CNN weights, and integrate official weather-alert feeds.
- **ROADGUARD AI (Version 1.0):** *Predict. Explain. Prioritize. Prevent.*
