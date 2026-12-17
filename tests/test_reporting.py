"""Unit & workflow tests for Hazard Reporting, Speed Advisory, Simulator & CV Triage."""

from __future__ import annotations

import io
import unittest

from PIL import Image

from backend.services import road_service
from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import ImageValidationError
from database.init_db import init_database
from intelligence.intervention_simulator import InterventionSimulator
from intelligence.prioritization import ActionPrioritizationEngine
from intelligence.speed_advisory import SpeedAdvisoryEngine
from ml.data_ingestion.generator import SAMPLE_CORRIDORS


class TestReportingAndEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_database()

    def test_speed_advisory_disclaimers_and_bounds(self):
        engine = SpeedAdvisoryEngine()
        adv = engine.generate_advisory(
            posted_speed_kmh=80,
            surface_condition="Damaged",
            weather_condition="Heavy Rain",
            rainfall_mm_hr=20.0,
            visibility_m=200.0,
            curvature_index=0.80,
        )
        self.assertLessEqual(adv["suggested_cautionary_max_kmh"], 80)
        self.assertGreaterEqual(adv["suggested_cautionary_max_kmh"], 20)
        self.assertIn("non-binding", adv["compliance_note"].lower())

    def test_intervention_simulator_sensitivity(self):
        sim = InterventionSimulator()
        baseline = SAMPLE_CORRIDORS[0]
        res = sim.simulate(
            baseline_features=baseline,
            selected_interventions=["improve_surface", "upgrade_signage", "improve_lighting"],
            segment_id=baseline["segment_id"],
        )
        self.assertLess(
            res["simulated_assessment"]["assessment_score"],
            res["baseline_assessment"]["assessment_score"],
        )
        self.assertIn("not causally validated", res["scenario_label"].lower())

    def test_action_prioritization_multi_criteria(self):
        engine = ActionPrioritizationEngine()
        ranked = engine.rank_segments(SAMPLE_CORRIDORS)
        self.assertEqual(len(ranked), len(SAMPLE_CORRIDORS))
        self.assertGreaterEqual(ranked[0]["priority_score"], ranked[-1]["priority_score"])
        self.assertIn("supporting_evidence", ranked[0])

    def test_hazard_reporting_and_verification_flow(self):
        created = road_service.create_hazard_report(
            {
                "segment_id": "RG-NH48-001",
                "latitude": 12.8352,
                "longitude": 75.7724,
                "hazard_type": "Potholes",
                "severity_hint": "High",
                "description": "Unit test pothole report near curve shoulder.",
            }
        )
        self.assertEqual(created["verification_status"], "pending")
        analyst = road_service.authenticate_user("analyst", "Analyst@RoadGuard1!")
        self.assertIsNotNone(analyst)
        verified = road_service.verify_hazard_report(
            hazard_id=created["id"],
            new_status="verified",
            verifier_user_id=analyst["id"],
            notes="Verified in automated test.",
        )
        self.assertEqual(verified["verification_status"], "verified")

    def test_cv_oversize_rejection(self):
        oversize = b"0" * (11 * 1024 * 1024)
        with self.assertRaises(ImageValidationError):
            inspect_road_image(oversize, "huge.jpg")

        img = Image.new("RGB", (320, 240), (110, 110, 110))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        res = inspect_road_image(buf.getvalue(), "road.jpg")
        self.assertTrue(res["exif_stripped"])
        self.assertTrue(res["requires_human_confirmation"])


if __name__ == "__main__":
    unittest.main()
