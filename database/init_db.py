"""
ROADGUARD AI 3.0 — Database Initialization, Migrations & Idempotent India Seeding.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt

from config import settings
from database.connection import get_db
from database.models import create_tables
from ml.data_ingestion.generator import SAMPLE_CORRIDORS


def hash_password(plain_password: str) -> str:
    salt = bcrypt.gensalt(rounds=10)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except Exception:
        return False


def init_database(database_url: Optional[str] = None, seed_demo: bool = True) -> None:
    """Initialize schema, run v3.0 migrations, and idempotently seed India corridors, users, and complaints."""
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    with get_db(database_url) as conn:
        create_tables(conn)
        if not seed_demo:
            return

        # 1. Demo users
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            demo_users = [
                ("admin", "admin@roadguard.local", "Authority Administrator", "admin", "Admin@RoadGuard1!"),
                ("analyst", "analyst@roadguard.local", "Safety Risk Analyst", "analyst", "Analyst@RoadGuard1!"),
                ("citizen", "citizen@roadguard.local", "Public Road User", "public", "Citizen@RoadGuard1!"),
            ]
            for username, email, full_name, role, pwd in demo_users:
                conn.execute(
                    """
                    INSERT INTO users (username, email, full_name, role, password_hash, is_active, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (username, email, full_name, role, hash_password(pwd), now),
                )

        # 2. Upsert all sample Indian corridors (adds new multi-state corridors on existing DBs too)
        for seg in SAMPLE_CORRIDORS:
            exists = conn.execute(
                "SELECT id FROM road_segments WHERE segment_id = ?",
                (seg["segment_id"],),
            ).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO road_segments (
                        segment_id, name, state, district, city, region, road_category,
                        surface_condition, road_width_m, curvature_index, intersection_density,
                        gradient_pct, lighting_status, signage_quality, drainage_quality,
                        safety_barrier_status, posted_speed_kmh, traffic_density_level,
                        historical_incident_count, latitude, longitude, geometry_json,
                        data_source, collected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg["segment_id"],
                        seg["name"],
                        seg.get("state", "Karnataka"),
                        seg.get("district", "Unspecified District"),
                        seg.get("city", "Rural Corridor"),
                        seg["region"],
                        seg["road_category"],
                        seg["surface_condition"],
                        seg["road_width_m"],
                        seg["curvature_index"],
                        seg["intersection_density"],
                        seg["gradient_pct"],
                        seg["lighting_status"],
                        seg["signage_quality"],
                        "Poor" if seg["surface_condition"] in ("Poor", "Damaged") else "Fair",
                        "None" if seg["road_category"] == "Village Road" else "Partial",
                        seg["posted_speed_kmh"],
                        seg["traffic_density_level"],
                        seg["historical_incident_count"],
                        seg["latitude"],
                        seg["longitude"],
                        json.dumps(seg["geometry"]),
                        seg["data_source"],
                        now,
                    ),
                )
                w = seg["weather_default"]
                conn.execute(
                    """
                    INSERT INTO weather_observations (
                        segment_id, latitude, longitude, rainfall_mm_hr, temperature_c,
                        humidity_pct, wind_speed_kmh, visibility_m, weather_condition,
                        source, observed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'sample_corridor_baseline', ?)
                    """,
                    (
                        seg["segment_id"],
                        seg["latitude"],
                        seg["longitude"],
                        w["rainfall_mm_hr"],
                        w["temperature_c"],
                        w["humidity_pct"],
                        w["wind_speed_kmh"],
                        w["visibility_m"],
                        w["weather_condition"],
                        now,
                    ),
                )
            else:
                # Ensure state/district/city metadata is populated after v3 migration
                conn.execute(
                    """
                    UPDATE road_segments
                    SET state = ?, district = ?, city = ?
                    WHERE segment_id = ? AND district = 'Unspecified District'
                    """,
                    (
                        seg.get("state", "Karnataka"),
                        seg.get("district", "Unspecified District"),
                        seg.get("city", "Rural Corridor"),
                        seg["segment_id"],
                    ),
                )

        # 3. Seed sample hazard observations
        haz_count = conn.execute("SELECT COUNT(*) FROM hazard_reports").fetchone()[0]
        if haz_count == 0:
            seed_hazards = [
                ("RG-NH48-001", 12.8352, 75.7724, "Missing Curve Signage", "High", "Chevron warning board damaged ahead of blind descending hairpin curve.", "verified"),
                ("RG-MDR-003", 13.1362, 78.1291, "Potholes", "High", "Deep cluster of edge potholes near rural agricultural crossing.", "verified"),
                ("RG-NH75-007", 12.9442, 75.7866, "Waterlogging", "High", "Blocked shoulder drain causing standing rainwater across outer lane.", "verified"),
                ("RG-SH17-002", 12.5218, 76.8951, "Inadequate Lighting", "Medium", "Unlit rural junction approach with faded pedestrian crossing paint.", "pending"),
            ]
            for seg_id, lat, lon, h_type, sev, desc, status in seed_hazards:
                conn.execute(
                    """
                    INSERT INTO hazard_reports (
                        segment_id, reported_by_user_id, latitude, longitude,
                        hazard_type, severity_hint, description,
                        verification_status, created_at, updated_at
                    ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (seg_id, lat, lon, h_type, sev, desc, status, now, now),
                )

        # 4. Seed clearly labelled synthetic demo accident records
        acc_count = conn.execute("SELECT COUNT(*) FROM accident_records").fetchone()[0]
        if acc_count == 0:
            demo_accidents = [
                ("RG-NH48-001", 12.8340, 75.7712, "Fatal", "Heavy Rain", "Dark - Unlit", "Wet", 1, 2, 2, 120),
                ("RG-NH48-001", 12.8355, 75.7729, "Serious", "Heavy Rain", "Dark - Unlit", "Wet", 1, 1, 2, 95),
                ("RG-NH48-001", 12.8364, 75.7740, "Serious", "Fog", "Dawn/Dusk", "Wet", 1, 2, 1, 60),
                ("RG-NH48-001", 12.8348, 75.7720, "Minor", "Clear", "Daylight", "Dry", 0, 2, 1, 30),
                ("RG-NH75-007", 12.9430, 75.7852, "Fatal", "Heavy Rain", "Dark - Unlit", "Flooded", 1, 2, 3, 110),
                ("RG-NH75-007", 12.9445, 75.7868, "Serious", "Heavy Rain", "Dark - Lit", "Wet", 1, 1, 2, 75),
                ("RG-NH75-007", 12.9452, 75.7879, "Serious", "Light Rain", "Daylight", "Wet", 1, 2, 1, 45),
                ("RG-NH75-007", 12.9439, 75.7860, "Minor", "Clear", "Daylight", "Dry", 0, 1, 1, 18),
                ("RG-SH17-002", 12.5210, 76.8945, "Serious", "Light Rain", "Dark - Unlit", "Wet", 1, 2, 2, 85),
                ("RG-SH17-002", 12.5222, 76.8955, "Minor", "Clear", "Daylight", "Dry", 0, 2, 1, 40),
                ("RG-SH17-002", 12.5229, 76.8962, "Serious", "Clear", "Dawn/Dusk", "Dry", 1, 2, 1, 22),
                ("RG-MDR-003", 13.1355, 78.1282, "Serious", "Fog", "Dark - Unlit", "Dry", 1, 1, 2, 65),
                ("RG-MDR-003", 13.1369, 78.1299, "Minor", "Clear", "Daylight", "Dry", 0, 2, 1, 28),
                ("RG-VR-005", 13.4342, 77.7305, "Fatal", "Fog", "Dark - Unlit", "Wet", 1, 1, 1, 55),
                ("RG-VR-005", 13.4360, 77.7318, "Serious", "Light Rain", "Dark - Unlit", "Wet", 0, 1, 1, 15),
                ("RG-SH03-006", 13.3392, 77.1139, "Minor", "Cloudy", "Daylight", "Dry", 0, 2, 1, 50),
                ("RG-MH66-009", 17.9125, 73.4712, "Fatal", "Heavy Rain", "Dark - Unlit", "Wet", 1, 2, 2, 42),
                ("RG-MH66-009", 17.9136, 73.4720, "Serious", "Heavy Rain", "Dark - Unlit", "Wet", 1, 1, 1, 20),
                ("RG-UP27-010", 26.9254, 81.1927, "Serious", "Fog", "Dark - Unlit", "Dry", 1, 3, 2, 14),
            ]
            for seg_id, lat, lon, sev, w_cond, light, surf, spd, veh, cas, days_ago in demo_accidents:
                occ = (now_dt - timedelta(days=days_ago)).isoformat()
                conn.execute(
                    """
                    INSERT INTO accident_records (
                        segment_id, latitude, longitude, severity, weather_condition,
                        lighting_condition, road_surface, speed_related,
                        vehicles_involved, casualties_count, occurred_at, source_provenance
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'synthetic_corridor_demo')
                    """,
                    (seg_id, lat, lon, sev, w_cond, light, surf, spd, veh, cas, occ),
                )

        # 5. Seed initial inspection tasks
        task_count = conn.execute("SELECT COUNT(*) FROM inspection_tasks").fetchone()[0]
        if task_count == 0:
            seed_tasks = [
                ("RG-NH48-001", "Inspect blind hairpin chevron signage & drainage shoulder", "Critical", "District Highway Engineer (Hassan)", "in_progress", (now_dt + timedelta(days=3)).date().isoformat(), "Corroborated by verified Missing Curve Signage report."),
                ("RG-NH75-007", "Clear blocked shoulder culvert and evaluate anti-skid overlay", "Critical", "Monsoon Rapid Response Team", "open", (now_dt + timedelta(days=5)).date().isoformat(), "Recurring waterlogging reported during heavy rainfall."),
                ("RG-MDR-003", "Patch agricultural crossing pothole cluster", "High", "Rural PWD Maintenance Unit", "open", (now_dt + timedelta(days=7)).date().isoformat(), "Verified pothole hazard near rural junction."),
            ]
            for seg_id, title, prio, assignee, st, due, notes in seed_tasks:
                conn.execute(
                    """
                    INSERT INTO inspection_tasks (
                        segment_id, title, priority_category, assigned_to,
                        status, due_date, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (seg_id, title, prio, assignee, st, due, notes, now, now),
                )

        # 6. Seed multilingual Indian complaints (Hindi, Hinglish, Bengali, Tamil)
        cmp_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
        if cmp_count == 0:
            seed_complaints = [
                (
                    "RG-CMP-2026-0001",
                    "RG-UP27-010",
                    "Uttar Pradesh",
                    "Barabanki",
                    "Barabanki",
                    26.9254,
                    81.1927,
                    1,
                    "hi-IN",
                    "हमारे इलाके की सड़क पर बहुत गड्ढे हैं और बारिश में पानी भर जाता है।",
                    "There are deep potholes on our local road and water accumulates during rain.",
                    "Potholes",
                    "High",
                    "Verified",
                    "PWD Barabanki Division",
                ),
                (
                    "RG-CMP-2026-0002",
                    "RG-MH66-009",
                    "Maharashtra",
                    "Raigad",
                    "Poladpur",
                    17.9125,
                    73.4712,
                    1,
                    "hinglish",
                    "NH-66 Kashedi ghat par streetlights nahi hain aur sharp mod par bahut andhera rehta hai.",
                    "Streetlights are missing on NH-66 Kashedi ghat and sharp curve remains very dark.",
                    "Missing streetlights",
                    "High",
                    "Assigned",
                    "Konkan Highway Electrical Unit",
                ),
                (
                    "RG-CMP-2026-0003",
                    "RG-AS37-012",
                    "Assam",
                    "Golaghat",
                    "Bokakhat",
                    26.6345,
                    93.5972,
                    1,
                    "bn-IN",
                    "আমাদের এলাকার রাস্তা খুব খারাপ এবং বর্ষায় জল জমে থাকে।",
                    "Our area road surface is severely damaged and waterlogs during monsoon.",
                    "Damaged road surface",
                    "High",
                    "Under Review",
                    None,
                ),
                (
                    "RG-CMP-2026-0004",
                    "RG-TN49-011",
                    "Tamil Nadu",
                    "Chengalpattu",
                    "Mahabalipuram",
                    12.6208,
                    80.1945,
                    1,
                    "ta-IN",
                    "SH-49 சந்திப்பில் வழிகாட்டி பலகை சேதமடைந்துள்ளது.",
                    "Traffic warning signboard is damaged at SH-49 rural junction.",
                    "Damaged traffic signs",
                    "Medium",
                    "Submitted",
                    None,
                ),
            ]
            for (
                code, seg_id, state, dist, city, lat, lon, consent, lang,
                orig, eng, cat, sev, status, assignee
            ) in seed_complaints:
                conn.execute(
                    """
                    INSERT INTO complaints (
                        complaint_code, segment_id, state, district, city,
                        latitude, longitude, location_consent, language_code,
                        original_text, english_summary, category, severity_hint,
                        status, assigned_to, voice_retained_seconds, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        code, seg_id, state, dist, city, lat, lon, consent, lang,
                        orig, eng, cat, sev, status, assignee, now, now,
                    ),
                )

        # 7. Register active ML model metadata
        meta_file = settings.ML_MODELS_DIR / "model_metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            eval_file = settings.ML_MODELS_DIR / "evaluation_results.json"
            eval_data = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.exists() else {}
            conn.execute(
                """
                INSERT OR IGNORE INTO model_versions (
                    model_version, algorithm, metrics_json, is_synthetic_benchmark, is_active, trained_at
                ) VALUES (?, ?, ?, ?, 1, ?)
                """,
                (
                    meta.get("model_version", "rg-ml-v2.0"),
                    meta.get("selected_model", "LogisticRegression"),
                    json.dumps(eval_data),
                    1 if meta.get("is_synthetic_development_data", True) else 0,
                    meta.get("trained_at_utc", now),
                ),
            )


if __name__ == "__main__":
    init_database()
    print(f"Database initialized & migrated (v3.0) at {settings.DATABASE_URL}")
