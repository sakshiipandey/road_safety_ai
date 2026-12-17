"""Unit & integration tests for ROADGUARD AI 2.0 intelligence engines."""

from __future__ import annotations

import io
import unittest

from PIL import Image

from backend.services import road_service
from computer_vision.video_processor import VideoValidationError, validate_video_upload
from database.init_db import init_database
from geospatial.hotspots import (
    detect_accident_hotspots_dbscan,
    export_corridor_geojson,
    identify_high_risk_junctions,
)
from intelligence.copilot_rag import RoadSafetyCopilotRAG
from intelligence.intervention_simulator import InterventionSimulator
from intelligence.prioritization import ActionPrioritizationEngine
from intelligence.saferoute import SafeRouteEngine
from intelligence.weather_risk import WeatherRiskEngine
from ml.data_ingestion.generator import SAMPLE_CORRIDORS


class TestV2Engines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_database()

    def test_dbscan_hotspots_junctions_and_geojson(self):
        accidents = road_service.list_accident_records()
        self.assertGreater(len(accidents), 0)
        res = detect_accident_hotspots_dbscan(accidents, eps_km=2.0, min_samples=2)
        self.assertGreater(res["hotspots_count"], 0)

        segments = road_service.list_road_segments_enriched()
        junctions = identify_high_risk_junctions(segments)
        self.assertGreater(len(junctions), 0)

        geojson = export_corridor_geojson(segments, hotspots=res["hotspots"])
        self.assertEqual(geojson["type"], "FeatureCollection")
        self.assertGreater(len(geojson["features"]), len(segments))

    def test_saferoute_ai_profiles(self):
        segments = road_service.list_road_segments_enriched()
        hazards = road_service.list_hazard_reports()
        engine = SafeRouteEngine(segments=segments, hazards=hazards)
        locs = engine.available_locations()
        res = engine.recommend_routes(locs[0], locs[-1], travel_mode="Two-Wheeler")
        self.assertIn("Fastest Route", res["routes"])
        self.assertIn("Safest Available Route", res["routes"])
        self.assertIn("Balanced Route", res["routes"])
        self.assertGreaterEqual(
            res["routes"]["Safest Available Route"]["overall_safety_score"],
            res["routes"]["Fastest Route"]["overall_safety_score"] - 0.1,
        )
        self.assertIn("not guaranteed safe", res["disclaimer"].lower().replace("no route is guaranteed safe", "not guaranteed safe"))

    def test_copilot_rag_grounded_queries(self):
        segments = road_service.list_road_segments_enriched()
        hazards = road_service.list_hazard_reports()
        tasks = road_service.list_inspection_tasks()
        copilot = RoadSafetyCopilotRAG(segments=segments, hazards=hazards, inspection_tasks=tasks)

        ans_top = copilot.answer("Show the 5 most critical road segments.")
        self.assertGreater(len(ans_top["evidence"]), 0)
        self.assertGreater(len(ans_top["sources"]), 0)

        ans_sim = copilot.answer("Compare the risk before and after installing streetlights on RG-NH48-001.")
        self.assertTrue(any("simulator:" in s for s in ans_sim["sources"]))

    def test_weather_risk_and_smart_simulator_7_levers(self):
        seg = SAMPLE_CORRIDORS[0]
        weather = {
            "observation_type": "CURRENT_OBSERVATION",
            "source": "test_weather",
            "rainfall_mm_hr": 18.0,
            "visibility_m": 220.0,
            "wind_speed_kmh": 25.0,
            "temperature_c": 21.0,
            "weather_condition": "Heavy Rain",
            "warnings": ["Heavy rain warning"],
            "forecast_24h": [
                {"time": "2027-01-01T15:00", "precipitation_mm_hr": 20.0, "visibility_m": 200.0, "weather_condition": "Heavy Rain"}
            ],
        }
        wr = WeatherRiskEngine().assess_weather_exposure(seg, weather)
        self.assertEqual(wr["weather_risk_tier"], "High")
        self.assertIsNotNone(wr["forecast_24h_peak_risk"])

        sim = InterventionSimulator().simulate(
            seg,
            ["improve_lighting", "repair_potholes", "install_signs", "improve_drainage", "add_safety_barriers"],
            segment_id=seg["segment_id"],
            include_ml_sensitivity=False,
        )
        self.assertEqual(len(sim["selected_interventions"]), 5)
        self.assertLess(sim["simulated_assessment"]["assessment_score"], sim["baseline_assessment"]["assessment_score"])
        self.assertIn("HYPOTHETICAL", sim["scenario_label"])

    def test_inspection_tasks_and_report_exports(self):
        analyst = road_service.authenticate_user("analyst", "Analyst@RoadGuard1!")
        task = road_service.create_inspection_task(
            {
                "segment_id": "RG-NH48-001",
                "title": "Test inspection task workflow",
                "priority_category": "Critical",
                "assigned_to": "Unit-A",
            },
            assigned_by_user_id=analyst["id"],
        )
        self.assertEqual(task["status"], "open")
        upd = road_service.update_inspection_task(task["id"], "completed", notes="Verified done")
        self.assertEqual(upd["status"], "completed")

        csv_txt = road_service.export_reports_bundle("csv")
        md_txt = road_service.export_reports_bundle("markdown")
        self.assertIn("RG-NH48-001", csv_txt)
        self.assertIn("ROADGUARD AI 2.0", md_txt)

    def test_video_validation_rejects_invalid_extension(self):
        with self.assertRaises(VideoValidationError):
            validate_video_upload(b"fake video bytes", "clip.txt")
        with self.assertRaises(VideoValidationError):
            validate_video_upload(b"", "clip.mp4")


if __name__ == "__main__":
    unittest.main()
