"""
ROADGUARD AI (Version 1.0) — Geospatial Road Network Manager.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from geospatial.geometry_features import (
    compute_curvature_index,
    compute_intersection_density,
    compute_polyline_length_km,
)
from intelligence.risk_engine import RuleBasedRiskEngine


def build_digital_twin_records(
    raw_segments: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """
    Enrich road segments with geometric features (length, curvature, sinuosity,
    intersection density), nearby hazard counts, and rule-based risk assessment.
    """
    hazards = hazards or []
    coords_list = [
        (
            json.loads(seg["geometry_json"])
            if "geometry_json" in seg and isinstance(seg["geometry_json"], str)
            else seg.get("geometry", [[seg.get("latitude", 0.0), seg.get("longitude", 0.0)]])
        )
        for seg in raw_segments
    ]
    inter_densities = compute_intersection_density(coords_list, radius_km=1.5)
    engine = RuleBasedRiskEngine()

    enriched: List[Dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        coords = coords_list[idx]
        curv = compute_curvature_index(coords)
        length_km = compute_polyline_length_km(coords)
        seg_id = seg["segment_id"]

        seg_hazards = [
            h for h in hazards
            if h.get("segment_id") == seg_id and h.get("verification_status") != "rejected"
        ]
        verified_count = sum(1 for h in seg_hazards if h.get("verification_status") == "verified")
        pending_count = sum(1 for h in seg_hazards if h.get("verification_status") == "pending")

        merged = dict(seg)
        merged["geometry"] = coords
        merged["length_km"] = length_km
        merged["computed_curvature_index"] = curv["curvature_index"]
        merged["sinuosity"] = curv["sinuosity"]
        merged["max_turn_deg"] = curv["max_turn_deg"]
        # Use explicit segment intersection density if present, otherwise computed
        if merged.get("intersection_density") is None:
            merged["intersection_density"] = inter_densities.get(idx, 1.0)
        merged["nearby_hazards_count"] = max(
            int(merged.get("nearby_hazards_count") or 0),
            len(seg_hazards),
        )
        merged["verified_hazards_count"] = verified_count
        merged["pending_hazards_count"] = pending_count

        assessment = engine.assess(merged, segment_id=seg_id)
        merged["risk_tier"] = assessment["risk_tier"]
        merged["risk_score"] = assessment["assessment_score"]
        merged["data_completeness_pct"] = assessment["data_completeness_pct"]
        merged["confidence_score"] = assessment["confidence_score"]
        merged["top_risk_drivers"] = assessment["top_risk_drivers"]
        merged["recommended_actions"] = assessment["recommended_actions"]
        enriched.append(merged)

    return enriched
