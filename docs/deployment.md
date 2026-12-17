# ROADGUARD AI (Version 1.0) — Deployment Guide

1. **Environment Variables:** Copy `.env.example` to `.env` and set a strong `ROADGUARD_SECRET_KEY`. Never commit `.env`.
2. **Database Persistence:** SQLite (`sqlite:///data/roadguard.db`) works locally and on single-volume hosts; for ephemeral container platforms, attach a persistent disk or set a managed database URL.
3. **Health Check:** Poll `GET /health` to confirm `status == "healthy"`, `database_connected == true`, and `ml_model_ready == true`.
4. **Startup Commands:**
   - Backend: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`
   - Frontend: `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`
