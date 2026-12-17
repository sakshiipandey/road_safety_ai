# ROADGUARD AI 2.0 — Dataset Documentation

> **Scientific Integrity Notice:** ROADGUARD AI 2.0 strictly separates open reference data, live/cached weather APIs, privacy-safe user hazard submissions, and clearly labelled synthetic development benchmarks.

## 1. OpenStreetMap (OSM) Road Network & Attributes
- **Source:** OpenStreetMap Contributors via Overpass API (`https://overpass-api.de/api/interpreter`)
- **License:** Open Database License (ODbL 1.0)
- **Collection Period:** On-demand with local disk cache (`data/raw/osm_cache/`)
- **Geographic Coverage:** Global; demonstrated on Karnataka rural & highway corridors
- **Features:** `segment_id`, `highway`, `geometry`, `maxspeed`, `surface`, `lit`, computed `curvature_index`, `sinuosity`
- **Missing Values & Limitations:** Rural/village roads often lack `maxspeed`, `surface`, and `lit` tags; OSM does not provide live traffic density or verified pavement ratings.

## 2. Open-Meteo Current Weather & 24-Hour Forecast API
- **Source:** Open-Meteo (`https://open-meteo.com`)
- **License:** CC BY 4.0
- **Collection Period:** Live current snapshot + 24-hour hourly forecast (`data/raw/weather_cache/`)
- **Geographic Coverage:** Global (~1–11 km gridded NWP)
- **Features:** `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `visibility`, `weather_code`
- **Limitations:** Strictly separates `CURRENT_OBSERVATION` from `FORECAST` arrays; gridded resolution may miss hyper-local fog pockets.

## 3. Ministry of Road Transport and Highways (MoRTH) Reference Context
- **Source:** MoRTH Annual *Road Accidents in India* Summaries (`https://morth.nic.in`)
- **License:** Government Open Statistical Publication
- **Geographic Coverage:** India (National / State aggregate)
- **Limitations:** Used strictly for problem framing—aggregate statistics are never disaggregated into segment-level supervised training labels.

## 4. Synthetic Risk Development Benchmark (`synthetic_dev_road_segments.csv`)
- **Source:** Deterministic generator (`ml/data_ingestion/generator.py`, `n=1,500`, `seed=42`)
- **License:** MIT / Project Development Artifact
- **Features:** 18 infrastructure, environmental, speed, and hazard features + `corridor_cluster` + `risk_tier` (`Low`, `Medium`, `High`)
- **Missing Values:** Controlled missingness on `road_width_m` (~11.1%), `gradient_pct` (~12.5%), `visibility_m` (~8.6%)
- **Limitations:** Clearly tagged `is_synthetic_development_data = true` for ML benchmarking only.

## 5. Synthetic Severity Development Benchmark (`synthetic_dev_severity.csv`)
- **Source:** Deterministic generator (`ml/data_ingestion/generator.py`, `n=1,600`, `seed=99`)
- **License:** MIT / Project Development Artifact
- **Features:** `road_category`, `weather_condition`, `lighting_condition`, `road_surface`, `posted_speed_kmh`, `vehicle_speed_kmh`, `curvature_index`, `visibility_m`, `vehicles_involved`, `heavy_vehicle_involved`, `vulnerable_road_user_involved`, `junction_proximity`, `emergency_response_delay_min`, `severity` (`Minor`, `Serious`, `Fatal`)
- **Limitations:** Synthetic benchmark modeling outcome severity conditional on an incident context—not empirical police trauma data.

## 6. Application Observational Data (`hazard_reports`, `road_images`, `accident_records`)
- **Source:** SQLite database (`data/roadguard.db`)
- **Privacy & Provenance:** Uploaded photos strip EXIF/GPS metadata; seeded demonstration accident records are tagged `source_provenance = 'synthetic_corridor_demo'`.
