"""
ROADGUARD AI 3.0 — Versioned SQLite Schema Migration Runner.

Non-destructively upgrades existing v1.0 / v2.0 databases (`data/roadguard.db`) to v3.0.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Callable, List, Tuple


def _migration_001_baseline_schema(conn: sqlite3.Connection) -> None:
    from database.models import SCHEMA_STATEMENTS

    for stmt in SCHEMA_STATEMENTS:
        conn.execute(stmt)


def _migration_002_v2_inspection_and_accidents(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inspection_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id TEXT NOT NULL,
            title TEXT NOT NULL,
            priority_category TEXT NOT NULL CHECK (priority_category IN ('Critical', 'High', 'Medium', 'Low')),
            assigned_to TEXT NOT NULL DEFAULT 'Unassigned',
            assigned_by_user_id INTEGER,
            status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'completed', 'deferred')) DEFAULT 'open',
            due_date TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE CASCADE,
            FOREIGN KEY (assigned_by_user_id) REFERENCES users(id) ON DELETE SET NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS accident_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id TEXT,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            severity TEXT NOT NULL CHECK (severity IN ('Minor', 'Serious', 'Fatal')),
            weather_condition TEXT NOT NULL DEFAULT 'Clear',
            lighting_condition TEXT NOT NULL DEFAULT 'Daylight',
            road_surface TEXT NOT NULL DEFAULT 'Dry',
            speed_related INTEGER NOT NULL DEFAULT 0,
            vehicles_involved INTEGER NOT NULL DEFAULT 1,
            casualties_count INTEGER NOT NULL DEFAULT 1,
            occurred_at TEXT NOT NULL,
            source_provenance TEXT NOT NULL DEFAULT 'synthetic_corridor_demo',
            FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE SET NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inspection_segment ON inspection_tasks(segment_id);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inspection_status ON inspection_tasks(status);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_accident_segment ON accident_records(segment_id);")

    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(road_segments)").fetchall()}
    for col_name, col_def in {
        "drainage_quality": "TEXT NOT NULL DEFAULT 'Fair'",
        "safety_barrier_status": "TEXT NOT NULL DEFAULT 'Partial'",
    }.items():
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE road_segments ADD COLUMN {col_name} {col_def};")


def _migration_003_v3_india_hierarchy_and_complaints(conn: sqlite3.Connection) -> None:
    """Add State/District/City columns to road_segments and create multilingual `complaints` table."""
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(road_segments)").fetchall()}
    for col_name, col_def in {
        "state": "TEXT NOT NULL DEFAULT 'Karnataka'",
        "district": "TEXT NOT NULL DEFAULT 'Unspecified District'",
        "city": "TEXT NOT NULL DEFAULT 'Rural Corridor'",
    }.items():
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE road_segments ADD COLUMN {col_name} {col_def};")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_code TEXT NOT NULL UNIQUE,
            segment_id TEXT,
            state TEXT NOT NULL DEFAULT 'Karnataka',
            district TEXT NOT NULL DEFAULT 'Unspecified District',
            city TEXT NOT NULL DEFAULT 'Rural Corridor',
            latitude REAL,
            longitude REAL,
            location_consent INTEGER NOT NULL DEFAULT 0,
            language_code TEXT NOT NULL DEFAULT 'en-IN',
            original_text TEXT NOT NULL,
            english_summary TEXT NOT NULL,
            category TEXT NOT NULL,
            severity_hint TEXT NOT NULL CHECK (severity_hint IN ('Low', 'Medium', 'High')) DEFAULT 'Medium',
            status TEXT NOT NULL CHECK (
                status IN ('Submitted', 'Under Review', 'Verified', 'Assigned', 'In Progress', 'Resolved', 'Rejected')
            ) DEFAULT 'Submitted',
            duplicate_of_id INTEGER,
            image_id INTEGER,
            before_image_id INTEGER,
            after_image_id INTEGER,
            assigned_to TEXT,
            voice_retained_seconds INTEGER NOT NULL DEFAULT 0,
            verification_notes TEXT,
            reported_by_user_id INTEGER,
            verified_by_user_id INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (segment_id) REFERENCES road_segments(segment_id) ON DELETE SET NULL,
            FOREIGN KEY (duplicate_of_id) REFERENCES complaints(id) ON DELETE SET NULL,
            FOREIGN KEY (image_id) REFERENCES road_images(id) ON DELETE SET NULL,
            FOREIGN KEY (before_image_id) REFERENCES road_images(id) ON DELETE SET NULL,
            FOREIGN KEY (after_image_id) REFERENCES road_images(id) ON DELETE SET NULL,
            FOREIGN KEY (reported_by_user_id) REFERENCES users(id) ON DELETE SET NULL,
            FOREIGN KEY (verified_by_user_id) REFERENCES users(id) ON DELETE SET NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_complaints_state ON complaints(state, district);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_complaints_segment ON complaints(segment_id);")


MIGRATIONS: List[Tuple[str, str, Callable[[sqlite3.Connection], None]]] = [
    ("001_baseline_schema", "Create baseline v1.0 tables and indexes", _migration_001_baseline_schema),
    ("002_v2_inspection_and_accidents", "Add v2.0 inspection_tasks, accident_records, and drainage/barrier columns", _migration_002_v2_inspection_and_accidents),
    ("003_v3_india_hierarchy_and_complaints", "Add State/District/City hierarchy and multilingual Voice-to-Action complaints table", _migration_003_v3_india_hierarchy_and_complaints),
]


def run_migrations(conn: sqlite3.Connection) -> List[str]:
    """Apply all pending migrations idempotently and return newly applied version IDs."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );
        """
    )
    applied = {
        row[0]
        for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: List[str] = []
    now = datetime.now(timezone.utc).isoformat()
    for version, desc, fn in MIGRATIONS:
        if version not in applied:
            fn(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (version, desc, now),
            )
            newly_applied.append(version)
    conn.commit()
    return newly_applied
