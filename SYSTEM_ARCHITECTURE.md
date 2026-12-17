# ROADGUARD AI 3.0 — System Architecture

```mermaid
flowchart TB
    subgraph Citizens["Citizens & Field Users (Mobile-Friendly / Multilingual)"]
        BS["BhashaSetu: Speak Your Road Problem\nMic Audio (saaras:v4) | 11+ Languages | Photo | GPS Consent"]
    end

    subgraph Authorities["Government Command Center (13 Pages | Light & Dark Themes)"]
        UI["Streamlit Multilingual Command Center\nExecutive | India Map | Risk Lab | AI Vision | BhashaSetu\nSafeRoute | Copilot | Weather | Simulator | Priority | Tracking | Analytics | Users"]
    end

    subgraph API["FastAPI Backend (/api/v1/* & /health)"]
        SEC["JWT HS256 | Bcrypt | RBAC | Rate Limiter | EXIF Strip | Ephemeral Audio (0s Retention)"]
    end

    subgraph Sarvam["Sarvam AI Multilingual Layer (integrations/sarvam_ai.py)"]
        STT["Saaras v4 STT\nTranscribe / Codemix / Translit / Translate"]
        TR["Sarvam Translate v1 / Mayura v1\nCached + Terminology-Preserving"]
        TTS["Bulbul v4 Flash TTS\n11 Indic + EN-IN Voices"]
        LLM["Sarvam 105B\nGrounded Copilot & Entity Extraction"]
        DOC["Sarvam Vision (/doc-ai/v1)\nScanned Inspection Document OCR"]
    end

    subgraph Core["Road Safety Intelligence Engines"]
        RISK["Risk & Severity ML\nLR, RF, HistGB/LGBM, XGB + SHAP"]
        CV["Computer Vision\nYOLO/ONNX + Video Frames + Honest Triage"]
        GEO["India Geospatial\nState/District/City + DBSCAN + GeoJSON"]
        ROUTE["SafeRoute AI\nNetworkX Fastest / Safest / Balanced"]
        COMP["Voice-to-Action & Priority\nDuplicate Check + 7-State Lifecycle + Tasks"]
    end

    DB[("SQLite Database\n12 Tables incl. complaints, schema_migrations, inspection_tasks, accident_records")]

    BS --> API
    UI --> API
    API --> Sarvam
    API --> Core
    Core --> DB
    API --> DB
```
