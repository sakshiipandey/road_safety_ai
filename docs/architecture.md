# ROADGUARD AI 2.0 — System Architecture

```mermaid
flowchart TB
    UI["Streamlit Smart Government Command Center (11 Pages)\nExecutive Overview | Live Intelligence | Hotspot Map | CV Lab | SafeRoute AI | Risk & Severity | Copilot | Simulator | Authority Center | Reports"]
    API["FastAPI REST API (/api/v1/* & /health)\nHS256 JWT Auth | Bcrypt | RBAC | Rate Limiter | Pydantic Validation"]
    subgraph Engines["Six+ Intelligence & Analytics Engines"]
        E1["Hybrid Risk & Severity ML\nRule Engine + Calibrated ML"]
        E2["Geospatial Intelligence\nOSM + DBSCAN Hotspots + GeoJSON"]
        E3["Computer Vision Lab\nYOLO/ONNX + Video Frame Extraction"]
        E4["Explainable AI\nSHAP / Exact Linear Shapley + Permutation"]
        E5["SafeRoute AI\nRisk-Weighted NetworkX Routing"]
        E6["AI Safety Copilot\nTF-IDF Grounded RAG + Optional LLM"]
        E7["Smart Simulator & Prioritization\n7 Levers + Inspection Task Queue"]
    end
    DB[("SQLite Relational Database\n11 Tables incl. schema_migrations, inspection_tasks, accident_records")]

    UI --> API
    UI --> Engines
    API --> Engines
    API --> DB
    Engines --> DB
```
