"""Unit tests for SQLite relational schema, seeding & password security."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database.connection import get_db
from database.init_db import hash_password, init_database, verify_password
from ml.data_ingestion.generator import SAMPLE_CORRIDORS


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_rg.db"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_schema_tables_and_idempotent_seeding(self):
        init_database(database_url=self.db_url, seed_demo=True)
        # Re-run idempotently
        init_database(database_url=self.db_url, seed_demo=True)

        with get_db(self.db_url) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            expected = {
                "users",
                "road_segments",
                "hazard_reports",
                "risk_assessments",
                "weather_observations",
                "road_images",
                "intervention_scenarios",
                "model_versions",
                "inspection_tasks",
                "accident_records",
                "complaints",
                "schema_migrations",
            }
            self.assertTrue(expected.issubset(tables))
            seg_count = conn.execute("SELECT COUNT(*) FROM road_segments").fetchone()[0]
            self.assertEqual(seg_count, len(SAMPLE_CORRIDORS))
            cmp_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            self.assertGreaterEqual(cmp_count, 4)
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            self.assertEqual(user_count, 3)

    def test_bcrypt_password_hashing(self):
        hashed = hash_password("SecurePass123!")
        self.assertNotEqual(hashed, "SecurePass123!")
        self.assertTrue(verify_password("SecurePass123!", hashed))
        self.assertFalse(verify_password("WrongPassword", hashed))


if __name__ == "__main__":
    unittest.main()
