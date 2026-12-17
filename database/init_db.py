"""
ROADGUARD AI (Version 1.0) — Database Initialization & Idempotent Seeding.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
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
    """Initialize schema and optionally seed representative corridors, users, and baseline hazards."""
    now = datetime.now(timezone.utc).isoformat()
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
                        lighting_status, signage_quality, posted_speed_kmh,
                        traffic_density_level, historical_incident_count,
                        latitude, longitude, geometry_json, data_source, collected_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

        # 4. Register active ML model metadata if trained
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
                    meta.get("model_version", "rg-ml-v1.0"),
                    meta.get("selected_model", "RandomForest"),
                    json.dumps(eval_data),
                    1 if meta.get("is_synthetic_development_data", True) else 0,
                    meta.get("trained_at_utc", now),
                ),
            )


if __name__ == "__main__":
    init_database()
    print(f"Database initialized at {settings.DATABASE_URL}")
