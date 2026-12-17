# ROADGUARD AI 3.0 — 20 Likely Hackathon Judge Questions & Answers

1. **Q: Why use Sarvam AI instead of generic Western voice/LLM APIs?**  
   *A:* Rural Indian citizens report road hazards in Hindi, Hinglish, Bengali, Tamil, Telugu, and regional dialects. Sarvam's `saaras:v4` (native codemix/translit), `sarvam-translate:v1`, `bulbul:v4-flash` (11 Indian/EN-IN voices), and `sarvam-105b` handle Indian scripts and code-mixed road vocabulary accurately.
2. **Q: What happens if Sarvam API quota runs out or there is no internet in a rural district?**  
   *A:* Every Sarvam call has timeouts, retry logic, HTTP 429 quota detection, and disk translation caching. When unavailable, ROADGUARD AI 3.0 degrades gracefully to deterministic multilingual keyword NLP, offline TF-IDF RAG synthesis, and text confirmations without crashing or faking audio.
3. **Q: Do you store citizens' voice recordings or camera GPS metadata?**  
   *A:* No. Voice audio is transcribed in-memory (`voice_retained_seconds = 0`), uploaded photos strip all EXIF metadata, and GPS coordinates require explicit user consent (`location_consent`).
4. **Q: Why separate Road Condition Risk, Accident Likelihood, and Accident Severity?**  
   *A:* Conflating them misleads planners: a rural hairpin curve may have high crash likelihood at 60 km/h, whereas an expressway crash at 110 km/h has higher conditional `Fatal` severity. Separating them preserves scientific clarity.
5. **Q: Are your ML accuracies real-world crash prediction rates?**  
   *A:* No—and we explicitly label that! Without segment-level police crash ground truth, our supervised models are benchmarked on clearly labelled synthetic datasets (`synthetic_dev_road_segments.csv`, `synthetic_dev_severity.csv`) to prove leak-free preprocessing, Spatial Group CV, PR-AUC, and calibration.
6. **Q: Does your Computer Vision module use real YOLO or fake AI?**  
   *A:* It implements a genuine `ultralytics` YOLO + ONNX Runtime pipeline; however, since custom trained road-hazard weights aren't bundled, it explicitly flags `is_ai_model = False` and uses deterministic region-proposal visual triage requiring human confirmation.
7. **Q: How do you prevent LLM hallucinations in the AI Authority Copilot?**  
   *A:* The Copilot uses RAG over live SQLite records, XAI attributions, and simulator outputs, separates **Verified Evidence** from **Recommendations**, and cites exact source IDs (`segment:RG-NH48-001`, `complaint:RG-CMP-2026-0001`).
8. **Q: How does SafeRoute AI differ from Google Maps?**  
   *A:* Standard navigation optimizes travel time/distance; SafeRoute AI uses a configurable risk-aware NetworkX cost function balancing time against road condition risk, verified hazards, historical incidents, and weather exposure (**Fastest**, **Safest Available**, **Balanced**).
9. **Q: Can SafeRoute AI guarantee an accident-free trip?**  
   *A:* Never—it provides comparative corridor risk scores and explicit safety disclaimers.
10. **Q: How do you handle duplicate citizen complaints?**  
    *A:* `VoiceToActionComplaintEngine.check_duplicate` checks active complaints on the same segment or within 1 km Haversine radius with matching category and flags/links `duplicate_of_id`.
11. **Q: Can an unverified citizen complaint trigger road closures automatically?**  
    *A:* No. All complaints enter as `Submitted` and require Analyst/Admin human verification (`Under Review -> Verified -> Assigned -> In Progress -> Resolved`).
12. **Q: How do you prevent spatial data leakage in ML evaluation?**  
    *A:* We deduplicate before splitting and evaluate with `StratifiedGroupKFold` grouped by `corridor_cluster` alongside `StratifiedKFold`.
13. **Q: Why does OpenStreetMap need missingness tracking?**  
    *A:* On Indian rural roads, OSM often omits `maxspeed`, `lit`, and `surface`. Tracking Data Completeness % prevents overconfident scores on sparse tags.
14. **Q: How do you preserve road IDs like `NH-48` or `60 km/h` during translation?**  
    *A:* `SarvamClient._protect_road_terms` tokenizes road codes, complaint IDs, and numerical units before calling `/translate` and restores them identically afterward.
15. **Q: What does Sarvam Vision do vs YOLO?**  
    *A:* Sarvam Vision (`/doc-ai/v1`) parses scanned government PDFs/inspection reports; YOLO/visual triage inspects road-surface photographs and dashcam frames. They are strictly separated.
16. **Q: How does the What-If Intervention Simulator avoid misleading policymakers?**  
    *A:* Every output is labelled `HYPOTHETICAL`, lists explicit engineering assumptions and INR cost bands, and notes that score deltas reflect model sensitivity—not proven crash reductions.
17. **Q: How do you handle database upgrades without wiping existing data?**  
    *A:* Versioned SQLite migrations (`database/migrations.py` tracking `schema_migrations` 001->002->003) alter tables and add new entities idempotently.
18. **Q: Is the backend production-structured?**  
    *A:* Yes—FastAPI with Pydantic validation, HS256 JWT, `bcrypt`, RBAC, sliding-window rate limiting, structured logging, and `/health` readiness checks.
19. **Q: How can Indian state PWDs or NHAI pilot this?**  
    *A:* By plugging verified iRAD/eDAR segment-level crash logs into `ml/training/train.py` and deploying the FastAPI + Streamlit stack on state cloud infrastructure.
20. **Q: What is the single biggest social impact of ROADGUARD AI 3.0?**  
    *A:* Giving every rural citizen—regardless of English literacy—a voice in their own language (`BhashaSetu`) connected directly to explainable engineering triage before crashes happen.
