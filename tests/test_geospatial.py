"""Unit tests for Geospatial Digital Twin calculations & filtering."""

from __future__ import annotations

import unittest

from geospatial.geometry_features import (
    compute_curvature_index,
    compute_intersection_density,
    compute_polyline_length_km,
    filter_segments_by_bounds,
    haversine_km,
)
from geospatial.road_network import build_digital_twin_records
from ml.data_ingestion.generator import SAMPLE_CORRIDORS


class TestGeospatial(unittest.TestCase):
    def test_haversine_and_polyline_length(self):
        dist = haversine_km(12.9716, 77.5946, 12.9716, 77.6046)
        self.assertGreater(dist, 0.9)
        self.assertLess(dist, 1.3)

        length = compute_polyline_length_km([[12.97, 77.59], [12.98, 77.60]])
        self.assertGreater(length, 1.2)

    def test_curvature_straight_vs_hairpin(self):
        straight = [[12.0, 77.0], [12.01, 77.0], [12.02, 77.0], [12.03, 77.0]]
        hairpin = [[12.0, 77.0], [12.002, 77.003], [12.001, 77.001], [12.003, 77.004]]
        c_straight = compute_curvature_index(straight)
        c_hairpin = compute_curvature_index(hairpin)
        self.assertLess(c_straight["curvature_index"], c_hairpin["curvature_index"])

    def test_intersection_density_and_digital_twin(self):
        coords = [s["geometry"] for s in SAMPLE_CORRIDORS]
        densities = compute_intersection_density(coords)
        self.assertEqual(len(densities), len(SAMPLE_CORRIDORS))

        enriched = build_digital_twin_records(SAMPLE_CORRIDORS)
        self.assertEqual(len(enriched), len(SAMPLE_CORRIDORS))
        for seg in enriched:
            self.assertIn(seg["risk_tier"], ("Low", "Medium", "High"))
            self.assertIn("data_completeness_pct", seg)

        high_only = filter_segments_by_bounds(enriched, risk_tier="High")
        self.assertTrue(all(s["risk_tier"] == "High" for s in high_only))


if __name__ == "__main__":
    unittest.main()
