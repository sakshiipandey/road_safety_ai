"""Unit tests for ML ingestion, validation, training artifacts, prediction & explainability."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.data_ingestion.generator import generate_synthetic_dev_dataset
from ml.data_ingestion.validator import validate_and_clean_dataframe, validate_coordinates
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor


class TestMLPipeline(unittest.TestCase):
    def test_coordinate_validation(self):
        self.assertTrue(validate_coordinates(12.9716, 77.5946))
        self.assertFalse(validate_coordinates(95.0, 77.0))
        self.assertFalse(validate_coordinates(12.0, 185.0))
        self.assertFalse(validate_coordinates(None, 77.0))

    def test_empty_dataframe_validation(self):
        cleaned, report = validate_and_clean_dataframe(pd.DataFrame(), provenance="test")
        self.assertFalse(report.is_valid)
        self.assertEqual(len(cleaned), 0)

    def test_deduplication_and_synthetic_tag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = generate_synthetic_dev_dataset(
                n_samples=60,
                seed=7,
                output_path=Path(tmpdir) / "tmp_synth.csv",
            )
            dup_df = pd.concat([df, df.iloc[:5]], ignore_index=True)
            cleaned, report = validate_and_clean_dataframe(dup_df, provenance="unit_test")
            self.assertTrue(report.is_valid)
            self.assertEqual(report.duplicate_rows_removed, 5)
            self.assertTrue(bool(cleaned["is_synthetic_development_data"].all()))

    def test_ml_predictor_and_explainer(self):
        predictor = MLRiskPredictor()
        self.assertTrue(predictor.is_ready)

        sample_input = {
            "road_category": "State Highway",
            "surface_condition": "Poor",
            "road_width_m": None,
            "curvature_index": 0.82,
            "intersection_density": 3.0,
            "gradient_pct": 6.0,
            "lighting_status": "None",
            "signage_quality": "Missing",
            "rainfall_mm_hr": 18.0,
            "temperature_c": 22.0,
            "humidity_pct": 91.0,
            "wind_speed_kmh": 20.0,
            "visibility_m": 250.0,
            "weather_condition": "Heavy Rain",
            "posted_speed_kmh": 70,
            "traffic_density_level": "Moderate",
            "nearby_hazards_count": 3,
            "historical_incident_count": 3,
        }
        pred = predictor.predict(sample_input, segment_id="TEST-001", log_prediction=False)
        self.assertTrue(pred["available"])
        self.assertIn(pred["predicted_risk_tier"], ("Low", "Medium", "High"))
        self.assertLess(pred["data_completeness_pct"], 100.0)
        self.assertIn("Road Width (m)", pred["explanation"]["missing_features"])

        explainer = RiskExplainer()
        g_imp = explainer.get_global_feature_importance(top_k=5)
        self.assertTrue(g_imp["available"])
        self.assertGreater(len(g_imp["permutation_importance"]), 0)


if __name__ == "__main__":
    unittest.main()
