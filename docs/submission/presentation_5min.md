# ROADGUARD AI 2.0 — 5-Minute Technical Presentation Script

1. **0:00–0:45 | Problem & Scientific Positioning:**  
   Introduce **ROADGUARD AI 2.0** (*Predict. Explain. Route. Prioritize. Prevent.*) targeting **Safer Speeds on Rural Roads and Highways**. Highlight why reactive post-crash reports miss compounding infrastructure, geometry, and monsoon risks—and emphasize our strict scientific honesty policy (no fake crash probabilities, no fake CV weights).
2. **0:45–1:45 | Predictive Risk, Severity & Explainable AI:**  
   Show how **Predictive Risk Analytics** separates crash/infrastructure risk from **Accident Severity Analytics** (`Minor`/`Serious`/`Fatal`), uses leak-free pipelines with Spatial Group CV, PR-AUC, and calibration, and answers *"WHY is this road risky?"* via Shapley attribution and missing-data completeness %.
3. **1:45–2:45 | Geospatial Hotspots, Weather Intelligence & SafeRoute AI:**  
   Demonstrate **Accident Hotspot Map** (Haversine DBSCAN clustering + PyDeck heatmap + GeoJSON export), **Live Road Intelligence** (Open-Meteo current observations separated from 24h forecasts), and **SafeRoute AI** (Fastest vs Safest Available vs Balanced routes using NetworkX risk-aware costs).
4. **2:45–3:45 | Computer Vision Lab & AI Road Safety Copilot:**  
   Walk through **Road Hazard Detection Lab** (image EXIF stripping + video frame extraction + YOLO/ONNX pipeline with honest fallback triage) and **AI Safety Copilot** (RAG retrieving real database records with source citations).
5. **3:45–5:00 | Smart Intervention Simulator, Authority Action Center & Impact:**  
   Simulate 7 interventions (streetlights, potholes, signs, resurfacing, speed calming, drainage, barriers) with INR cost estimates, then assign an inspection task in the **Authority Action Center** and export a Markdown/CSV briefing. Close on district-level scalability and next steps with state PWD/MoRTH datasets.
