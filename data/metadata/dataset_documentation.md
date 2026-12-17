# ROADGUARD AI (Version 1.0) — Dataset Documentation

> **Scientific Integrity Notice:** ROADGUARD AI v1.0 strictly separates real public reference datasets, live/cached environmental observations, user-submitted hazard reports, and clearly labelled synthetic development data used for ML pipeline validation. Aggregate national statistics are **never** fabricated into segment-level accident ground truth.

---

## 1. OpenStreetMap (OSM) Road Network & Attributes
- **Dataset Name:** OpenStreetMap Road Network Extracts (via Overpass API / OSMnx)
- **Source:** OpenStreetMap Contributors (`https://www.openstreetmap.org`)
- **Collection Date:** On-demand live query with local timestamped JSON cache (`data/raw/osm_cache/`)
- **License:** Open Database License (ODbL 1.0)
- **Variables:** `segment_id`, `way_id`, `name`, `highway` (road category), `geometry` (LineString lat/lon points), `maxspeed`, `surface`, `lanes`, `lit`, `oneway`, `bridge`, `junction`
- **Geographic Coverage:** Global; demonstrated on Indian rural roads and highways (NH/SH/MDR/rural corridors)
- **Missing Values:** `maxspeed`, `surface`, `lit`, and `lanes` are frequently missing on rural and village roads in OSM (often 40%–85% missingness)
- **Limitations:** OpenStreetMap does **not** provide live traffic density, real-time road damage, or verified pavement condition ratings. Missing tags must be tracked explicitly in data completeness scores.

---

## 2. Open-Meteo Weather & Environmental Observations
- **Dataset Name:** Open-Meteo Forecast & Historical Weather API
- **Source:** Open-Meteo (`https://open-meteo.com`)
- **Collection Date:** Real-time and historical hourly timestamps
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Variables:** `temperature_2m`, `relative_humidity_2m`, `precipitation` / `rain`, `wind_speed_10m`, `visibility`, `weather_code`
- **Geographic Coverage:** Global gridded reanalysis & NWP (~1–11 km spatial resolution)
- **Missing Values:** Occasional missing `visibility` depending on model run; handled via explicit missingness tracking
- **Limitations:** Gridded weather estimates may miss hyper-local microclimates (e.g., localized valley fog or flash waterlogging on a 200 m rural road curve).

---

## 3. Ministry of Road Transport and Highways (MoRTH) Reference Statistics
- **Dataset Name:** Road Accidents in India — Official Annual Reference Summaries (MoRTH)
- **Source:** Ministry of Road Transport and Highways, Government of India (`https://morth.nic.in`)
- **Collection Date:** Annual national/state statistical publications (reference context only)
- **License:** Government Open Data / Public Statistical Report
- **Variables:** Aggregate state/national counts by road category (NH, SH, Other Roads), weather condition, junction type, and speeding contribution
- **Geographic Coverage:** India (National and State/UT aggregate level)
- **Missing Values:** Rural minor-road under-reporting is a documented limitation
- **Limitations:** **CRITICAL:** Aggregate national/state statistics cannot be disaggregated into individual road-segment training labels. MoRTH context is used purely for problem framing and macro-level documentation—never as segment-level supervised targets.

---

## 4. User-Submitted Road Hazard Observations
- **Dataset Name:** ROADGUARD AI Citizen & Authority Hazard Reports
- **Source:** Application database (`hazard_reports` & `road_images` tables)
- **Collection Date:** Continuous upon submission
- **License:** Application-owned observational data (privacy-preserving; EXIF GPS/device metadata stripped from uploaded images)
- **Variables:** `segment_id`, `latitude`, `longitude`, `hazard_type`, `severity_hint`, `description`, `verification_status`, `created_at`
- **Geographic Coverage:** User-reported corridors
- **Missing Values:** Optional image attachment and optional landmark notes
- **Limitations:** Unverified crowd reports are subject to reporting bias and must undergo analyst/administrator review before influencing authority priority queues.

---

## 5. Synthetic Development & Benchmarking Dataset (Supervised ML Prototype)
- **Dataset Name:** `synthetic_dev_road_segments.csv`
- **Source:** Deterministic domain-informed synthetic generator (`ml/data_ingestion/generator.py`)
- **Collection Date:** Generated deterministically at pipeline build time (`seed=42`)
- **License:** MIT / Project Development Artifact
- **Variables:**
  - Infrastructure: `road_category`, `surface_condition`, `road_width_m`, `curvature_index`, `intersection_density`, `gradient_pct`, `lighting_status`, `signage_quality`
  - Environmental: `rainfall_mm_hr`, `temperature_c`, `humidity_pct`, `wind_speed_kmh`, `visibility_m`, `weather_condition`
  - Traffic & Location: `posted_speed_kmh`, `traffic_density_level`, `nearby_hazards_count`, `historical_incident_count`
  - Target (Synthetic Risk Tier): `risk_tier` (`Low`, `Medium`, `High`)
- **Geographic Coverage:** Synthetic feature space modeled after rural highways and district roads
- **Missing Values:** Controlled realistic missingness injected (~8%–15% on `road_width_m`, `gradient_pct`, `visibility_m`) to test imputation pipelines
- **Limitations:** **CRITICAL:** Labels are derived from structured domain heuristics + controlled noise for demonstrating ML engineering, cross-validation, class-imbalance handling, and SHAP/permutation explainability. Performance metrics on this dataset measure pipeline fidelity on synthetic benchmarks—**not** real-world crash prediction accuracy.
