# ROADGUARD AI (Version 1.0) — System Architecture

## Layered Modular Design

```text
+-------------------------------------------------------------------+
|  Streamlit Smart-City Command Center (app.py + frontend/pages/*)  |
|  10 Pages | Custom Navy/Cyan CSS | Plotly | PyDeck Digital Twin   |
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         v                                                 v
+-------------------------------+       +---------------------------+
| FastAPI REST API              |       | Six Intelligence Engines  |
| - JWT HS256 Auth & RBAC       |       | 1. Hybrid Risk Engine     |
| - Pydantic Validation         | <---> | 2. Geospatial Twin        |
| - Sliding-Window Rate Limiter |       | 3. CV Visual Triage       |
| - EXIF-Stripped Image Upload  |       | 4. XAI & Transparency     |
+---------------+---------------+       | 5. Intervention Simulator |
                |                       | 6. Action Prioritization  |
                v                       +-------------+-------------+
+-------------------------------+                     |
| SQLite Relational Database    | <-------------------+
| 8 Normalized Tables + FKs     |
+-------------------------------+
```

## Key Architectural Decisions
1. **Offline Resilience + Live Enrichment:** Sample rural and highway corridors ship locally, while OpenStreetMap Overpass and Open-Meteo APIs enrich corridors dynamically with disk caching (`data/raw/`).
2. **Leak-Free ML Pipelines:** Feature engineering (`RoadFeatureEngineer`) and imputation/encoding/scaling (`ColumnTransformer`) sit inside `sklearn.pipeline.Pipeline` serialized via `joblib`.
3. **Privacy-By-Design Reporting:** Uploaded photos are decoded, re-encoded to strip EXIF/GPS tags, and never require public users to disclose personal contact details.
