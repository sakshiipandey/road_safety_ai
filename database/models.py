"""
ROADGUARD AI 2.0 — Relational Database Schema (SQLite DDL).

Entities:
1. users
2. road_segments
3. hazard_reports
4. risk_assessments
5. weather_observations
6. road_images
7. intervention_scenarios
8. model_versions
9. inspection_tasks (v2.0)
10. accident_records (v2.0)
11. schema_migrations (v2.0)
"""

from __future__ import annotations

import sqlite3

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        email TEXT NOT NULL UNIQUE,
        full_name TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('public', 'analyst', 'admin')) DEFAULT 'public',
        password_hash TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS road_segments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'Karnataka',
        district TEXT NOT NULL DEFAULT 'Unspecified District',
        city TEXT NOT NULL DEFAULT 'Rural Corridor',
        region TEXT NOT NULL DEFAULT 'Unspecified Corridor',
        road_category TEXT NOT NULL,
        surface_condition TEXT NOT NULL DEFAULT 'Fair',
        road_width_m REAL,
        curvature_index REAL NOT NULL DEFAULT 0.25,
        intersection_density REAL NOT NULL DEFAULT 1.5,
        gradient_pct REAL,
        lighting_status TEXT NOT NULL DEFAULT 'Partial',
        signage_quality TEXT NOT NULL DEFAULT 'Fair',
        drainage_quality TEXT NOT NULL DEFAULT 'Fair',
        safety_barrier_status TEXT NOT NULL DEFAULT 'Partial',
        posted_speed_kmh INTEGER NOT NULL DEFAULT 60,
        traffic_density_level TEXT NOT NULL DEFAULT 'Moderate',
        historical_incident_count INTEGER NOT NULL DEFAULT 0,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        geometry_json TEXT NOT NULL,
        data_source TEXT NOT NULL DEFAULT 'manual_entry',
        collected_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS road_images (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT,
        uploaded_by_user_id INTEGER,
        filename TEXT NOT NULL,
        stored_path TEXT NOT NULL,
        content_type TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL,
        analysis_mode TEXT NOT NULL,
        detected_classes_json TEXT NOT NULL,
        confidence_scores_json TEXT NOT NULL,
        user_confirmed_class TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE SET NULL,
        FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS hazard_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT,
        reported_by_user_id INTEGER,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        hazard_type TEXT NOT NULL,
        severity_hint TEXT NOT NULL CHECK (severity_hint IN ('Low', 'Medium', 'High')) DEFAULT 'Medium',
        description TEXT NOT NULL,
        image_id INTEGER,
        verification_status TEXT NOT NULL CHECK (verification_status IN ('pending', 'verified', 'rejected', 'resolved')) DEFAULT 'pending',
        verified_by_user_id INTEGER,
        verification_notes TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE SET NULL,
        FOREIGN KEY (reported_by_user_id) REFERENCES users(id) ON DELETE SET NULL,
        FOREIGN KEY (verified_by_user_id) REFERENCES users(id) ON DELETE SET NULL,
        FOREIGN KEY (image_id) REFERENCES road_images(id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS risk_assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT NOT NULL,
        assessment_mode TEXT NOT NULL CHECK (assessment_mode IN ('rule_based', 'ml_supervised', 'hybrid')),
        risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
        risk_score REAL NOT NULL,
        data_completeness_pct REAL NOT NULL,
        confidence_score REAL NOT NULL,
        contributing_factors_json TEXT NOT NULL,
        missing_factors_json TEXT NOT NULL,
        recommended_actions_json TEXT NOT NULL,
        model_version TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS weather_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        rainfall_mm_hr REAL NOT NULL DEFAULT 0.0,
        temperature_c REAL NOT NULL DEFAULT 25.0,
        humidity_pct REAL NOT NULL DEFAULT 60.0,
        wind_speed_kmh REAL NOT NULL DEFAULT 10.0,
        visibility_m REAL,
        weather_condition TEXT NOT NULL DEFAULT 'Clear',
        source TEXT NOT NULL DEFAULT 'open_meteo',
        observed_at TEXT NOT NULL,
        FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS intervention_scenarios (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        segment_id TEXT NOT NULL,
        created_by_user_id INTEGER,
        baseline_score REAL NOT NULL,
        baseline_tier TEXT NOT NULL,
        simulated_score REAL NOT NULL,
        simulated_tier TEXT NOT NULL,
        interventions_json TEXT NOT NULL,
        cost_category TEXT NOT NULL,
        feasibility TEXT NOT NULL,
        assumptions_text TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE CASCADE,
        FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS model_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_version TEXT NOT NULL UNIQUE,
        algorithm TEXT NOT NULL,
        metrics_json TEXT NOT NULL,
        is_synthetic_benchmark INTEGER NOT NULL DEFAULT 1,
        is_active INTEGER NOT NULL DEFAULT 1,
        trained_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_hazard_segment ON hazard_reports(segment_id);",
    "CREATE INDEX IF NOT EXISTS idx_hazard_status ON hazard_reports(verification_status);",
    "CREATE INDEX IF NOT EXISTS idx_risk_segment ON risk_assessments(segment_id);",
    "CREATE INDEX IF NOT EXISTS idx_weather_segment ON weather_observations(segment_id);",
]


def create_tables(conn: sqlite3.Connection) -> None:
    """Create all tables, run versioned migrations, and apply indexes idempotently."""
    from database.migrations import run_migrations

    for stmt in SCHEMA_STATEMENTS:
        conn.execute(stmt)
    run_migrations(conn)
    conn.commit()
