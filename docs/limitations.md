# ROADGUARD AI (Version 1.0) — Scientific Limitations & Deployment Guide

## Scientific Limitations
1. **No Calibrated Crash Probabilities:** Heuristic scores and synthetic-benchmark ML probabilities are relative risk indicators, not statistically calibrated real-world collision probabilities.
2. **Non-AI Computer Vision Default:** Without labelled local pothole/signage training imagery, the Computer Vision Lab performs deterministic visual triage (edge density, dark-pit clustering, specular water cues) and explicitly requires human confirmation.
3. **OpenStreetMap Completeness Gaps:** OSM lacks live traffic density and verified pavement quality; rural segments often omit `maxspeed`, `lit`, and `surface`.
4. **Non-Causal Simulator:** Intervention simulations reflect model/heuristic sensitivity to modified attributes and do not prove causal crash reductions.
5. **Advisory Speed Only:** Speed safety advisories are non-binding informational guidance and do not detect live vehicle speeds.

## Deployment Guide (`docs/deployment.md` summary)
- **Streamlit Community Cloud:** Deploy `app.py`, configure `.env` / secrets (`ROADGUARD_SECRET_KEY`), and ensure `ml/training/train.py` artifacts exist or run at build.
- **FastAPI Backend (Render / Railway / Fly.io):** Run `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` with a persistent PostgreSQL or mounted volume for `ROADGUARD_DATABASE_URL`, and verify `/health` returns `200 OK`.
