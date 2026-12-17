"""Integration tests for FastAPI REST endpoints, auth, RBAC & CV upload validation."""

from __future__ import annotations

import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from database.init_db import init_database


def _make_png_bytes(width: int = 240, height: int = 180) -> bytes:
    img = Image.new("RGB", (width, height), color=(90, 95, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_database()
        cls.client = TestClient(app)

    def _login(self, username: str, password: str) -> str:
        resp = self.client.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password},
        )
        self.assertEqual(resp.status_code, 200)
        return resp.json()["access_token"]

    def test_health_and_ml_status(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["database_connected"])
        self.assertTrue(data["ml_model_ready"])

        m = self.client.get("/api/v1/ml/status")
        self.assertEqual(m.status_code, 200)
        self.assertTrue(m.json()["ml_ready"])

    def test_rbac_protection_on_segment_creation(self):
        citizen_token = self._login("citizen", "Citizen@RoadGuard1!")
        r_forbidden = self.client.post(
            "/api/v1/segments",
            headers={"Authorization": f"Bearer {citizen_token}"},
            json={
                "segment_id": "RG-TEST-999",
                "name": "Test Segment",
                "road_category": "Village Road",
                "latitude": 12.9,
                "longitude": 77.5,
                "geometry": [[12.9, 77.5], [12.91, 77.51]],
            },
        )
        self.assertEqual(r_forbidden.status_code, 403)

    def test_risk_advisory_simulation_and_prioritization(self):
        r_risk = self.client.post(
            "/api/v1/assess-risk",
            json={
                "road_category": "State Highway",
                "surface_condition": "Poor",
                "curvature_index": 0.75,
                "lighting_status": "None",
                "signage_quality": "Missing",
                "weather_condition": "Heavy Rain",
                "rainfall_mm_hr": 15.0,
                "posted_speed_kmh": 70,
            },
        )
        self.assertEqual(r_risk.status_code, 200)
        self.assertEqual(r_risk.json()["rule_based"]["risk_tier"], "High")

        r_spd = self.client.post(
            "/api/v1/speed-advisory",
            json={
                "posted_speed_kmh": 80,
                "surface_condition": "Damaged",
                "weather_condition": "Fog",
                "visibility_m": 200,
                "curvature_index": 0.75,
            },
        )
        self.assertEqual(r_spd.status_code, 200)
        self.assertLess(r_spd.json()["suggested_cautionary_max_kmh"], 80)

        r_prio = self.client.get("/api/v1/prioritization")
        self.assertEqual(r_prio.status_code, 200)
        self.assertGreater(r_prio.json()["count"], 0)

    def test_vision_upload_validation(self):
        png = _make_png_bytes()
        r_ok = self.client.post(
            "/api/v1/vision/analyze",
            files={"file": ("road.png", png, "image/png")},
        )
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertTrue(body["exif_stripped"])
        self.assertFalse(body["is_ai_model"])

        r_bad = self.client.post(
            "/api/v1/vision/analyze",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_v2_endpoints_hotspots_saferoute_copilot_severity_reports(self):
        r_hs = self.client.get("/api/v1/hotspots")
        self.assertEqual(r_hs.status_code, 200)
        self.assertIn("dbscan", r_hs.json())
        self.assertIn("geojson", r_hs.json())

        r_sr = self.client.post(
            "/api/v1/saferoute",
            json={
                "origin": "Bengaluru (City Hub)",
                "destination": "Sakleshpur (NH-75)",
                "travel_mode": "Car / SUV",
            },
        )
        self.assertEqual(r_sr.status_code, 200)
        self.assertIn("Safest Available Route", r_sr.json()["routes"])

        r_cp = self.client.post(
            "/api/v1/copilot/query",
            json={"query": "Show the 5 most critical road segments."},
        )
        self.assertEqual(r_cp.status_code, 200)
        self.assertGreater(len(r_cp.json()["evidence"]), 0)

        r_sev = self.client.post(
            "/api/v1/predict-severity",
            json={
                "road_category": "National Highway",
                "weather_condition": "Heavy Rain",
                "lighting_condition": "Dark - Unlit",
                "road_surface": "Wet",
                "posted_speed_kmh": 80,
                "vehicle_speed_kmh": 100.0,
                "curvature_index": 0.7,
                "visibility_m": 250.0,
                "vehicles_involved": 2,
                "heavy_vehicle_involved": 1,
                "vulnerable_road_user_involved": 0,
                "junction_proximity": 1,
                "emergency_response_delay_min": 25.0,
            },
        )
        self.assertEqual(r_sev.status_code, 200)
        self.assertTrue(r_sev.json()["available"])
        self.assertIn(r_sev.json()["predicted_severity"], ("Minor", "Serious", "Fatal"))

        r_rep = self.client.get("/api/v1/reports/export?fmt=csv")
        self.assertEqual(r_rep.status_code, 200)
        self.assertIn("RG-NH48-001", r_rep.text)


if __name__ == "__main__":
    unittest.main()
