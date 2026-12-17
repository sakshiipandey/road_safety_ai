"""
ROADGUARD AI 2.0 — Database Initialization, Migrations & Idempotent Seeding.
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
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt(rounds=10)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except Exception:
        return False


def init_database(database_url: Optional[str] = None, seed_demo: bool = True) -> None:
    """Initialize schema, run v2.0 migrations, and seed representative corridors & demo records."""
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    with get_db(database_url) as conn:
        create_tables(conn)
        if not seed_demo:
            return

        # 1. Seed initial demo users if users table is empty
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

        # 2. Seed sample rural/highway corridors if road_segments table is empty
        seg_count = conn.execute("SELECT COUNT(*) FROM road_segments").fetchone()[0]
        if seg_count == 0:
            for seg in SAMPLE_CORRIDORS:
                conn.execute(
                    """
                    INSERT INTO road_segments (
                        segment_id, name, region, road_category, surface_condition,
                        road_width_m, curvature_index, intersection_density, gradient_pct,
                        lighting_status, signage_quality, drainage_quality, safety_barrier_status,
                        posted_speed_kmh, traffic_density_level, historical_incident_count,
                        latitude, longitude, geometry_json, data_source, collected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg["segment_id"],
                        seg["name"],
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

        # 3. Seed sample hazard observations if hazard_reports is empty
        haz_count = conn.execute("SELECT COUNT(*) FROM hazard_reports").fetchone()[0]
        if haz_count == 0:
            seed_hazards = [
                (
                    "RG-NH48-001",
                    12.8352,
                    75.7724,
                    "Missing Curve Signage",
                    "High",
                    "Chevron warning board damaged ahead of blind descending hairpin curve.",
                    "verified",
                ),
                (
                    "RG-MDR-003",
                    13.1362,
                    78.1291,
                    "Potholes",
                    "High",
                    "Deep cluster of edge potholes near rural agricultural crossing.",
                    "verified",
                ),
                (
                    "RG-NH75-007",
                    12.9442,
                    75.7866,
                    "Waterlogging",
                    "High",
                    "Blocked shoulder drain causing standing rainwater across outer lane.",
                    "verified",
                ),
                (
                    "RG-SH17-002",
                    12.5218,
                    76.8951,
                    "Inadequate Lighting",
                    "Medium",
                    "Unlit rural junction approach with faded pedestrian crossing paint.",
                    "pending",
                ),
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

        # 4. Seed clearly labelled synthetic demo accident records for Hotspot/Severity demo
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

        # 5. Seed initial inspection task if inspection_tasks is empty
        task_count = conn.execute("SELECT COUNT(*) FROM inspection_tasks").fetchone()[0]
        if task_count == 0:
            seed_tasks = [
                (
                    "RG-NH48-001",
                    "Inspect blind hairpin chevron signage & drainage shoulder",
                    "Critical",
                    "District Highway Engineer (Hassan)",
                    "in_progress",
                    (now_dt + timedelta(days=3)).date().isoformat(),
                    "Corroborated by verified Missing Curve Signage report.",
                ),
                (
                    "RG-NH75-007",
                    "Clear blocked shoulder culvert and evaluate anti-skid overlay",
                    "Critical",
                    "Monsoon Rapid Response Team",
                    "open",
                    (now_dt + timedelta(days=5)).date().isoformat(),
                    "Recurring waterlogging reported during heavy rainfall.",
                ),
                (
                    "RG-MDR-003",
                    "Patch agricultural crossing pothole cluster",
                    "High",
                    "Rural PWD Maintenance Unit",
                    "open",
                    (now_dt + timedelta(days=7)).date().isoformat(),
                    "Verified pothole hazard near rural junction.",
                ),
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

        # 6. Register active ML model metadata if trained
        meta_file = settings.ML_MODELS_DIR / "model_metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            eval_file = settings.ML_MODELS_DIR / "evaluation_results.json"
            eval_data = (
                json.loads(eval_file.read_text(encoding="utf-8"))
                if eval_file.exists()
                else {}
            )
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
    print(f"Database initialized & migrated at {settings.DATABASE_URL}")
