"""
ROADGUARD AI 2.0 — Phase 5: Smart What-If Road Safety Intervention Simulator.

Supports 7 targeted infrastructure & operational interventions with estimated cost
ranges, feasibility, and explicit hypothetical model-sensitivity disclaimers.
"""

from __future__ import annotations

from typing import Any, Dict, List

from intelligence.risk_engine import HybridRiskEngine, RuleBasedRiskEngine

INTERVENTION_CATALOG: Dict[str, Dict[str, Any]] = {
    "improve_lighting": {
        "label": "Install Streetlights & Solar Delineators",
        "cost_category": "Medium",
        "cost_range_inr_lakhs": "12 – 28 Lakhs / km",
        "cost_mid_lakhs": 20.0,
        "feasibility": "Moderate (4-8 Weeks)",
        "assumption": "Assumes unlit/partially lit curves and conflict zones receive adequate illumination.",
    },
    "repair_potholes": {
        "label": "Repair Potholes & Shoulder Edge Breaks",
        "cost_category": "Low",
        "cost_range_inr_lakhs": "3 – 8 Lakhs / km",
        "cost_mid_lakhs": 5.5,
        "feasibility": "High (Quick Win, 1-2 Weeks)",
        "assumption": "Assumes localized pothole clusters are patched and active surface hazards cleared.",
    },
    "install_signs": {
        "label": "Install Retro-Reflective Road & Curve Signs",
        "cost_category": "Low",
        "cost_range_inr_lakhs": "1.5 – 4 Lakhs / km",
        "cost_mid_lakhs": 2.75,
        "feasibility": "High (Quick Win, 1-2 Weeks)",
        "assumption": "Assumes missing/faded chevron boards, speed signs, and junction alerts are upgraded.",
    },
    "improve_surface": {
        "label": "Full Pavement Resurfacing & Anti-Skid Overlay",
        "cost_category": "High",
        "cost_range_inr_lakhs": "35 – 75 Lakhs / km",
        "cost_mid_lakhs": 55.0,
        "feasibility": "Medium-Term (Engineering Works)",
        "assumption": "Assumes degraded pavement is rehabilitated to 'Good' surface condition.",
    },
    "speed_management": {
        "label": "Add Speed Calming Measures & Rumble Strips",
        "cost_category": "Medium",
        "cost_range_inr_lakhs": "4 – 10 Lakhs / corridor",
        "cost_mid_lakhs": 7.0,
        "feasibility": "High (Traffic Engineering)",
        "assumption": "Models reducing posted/advisory approach speed by 15 km/h (floor 40 km/h).",
    },
    "improve_drainage": {
        "label": "Improve Storm Drainage & Culvert Clearance",
        "cost_category": "Medium",
        "cost_range_inr_lakhs": "8 – 20 Lakhs / km",
        "cost_mid_lakhs": 14.0,
        "feasibility": "Moderate (3-6 Weeks)",
        "assumption": "Models mitigated waterlogging and improved wet-weather sightline clearance.",
    },
    "add_safety_barriers": {
        "label": "Install W-Beam Crash Safety Barriers",
        "cost_category": "High",
        "cost_range_inr_lakhs": "22 – 45 Lakhs / km",
        "cost_mid_lakhs": 33.5,
        "feasibility": "Medium-Term (Civil Works)",
        "assumption": "Models roadside run-off hazard mitigation and curve edge guidance.",
    },
}

# Backward-compatible aliases from v1.0 keys
KEY_ALIASES = {
    "upgrade_signage": "install_signs",
    "address_visibility": "improve_drainage",
    "inspection_hazard_resolution": "repair_potholes",
}


class InterventionSimulator:
    """Simulates hypothetical road condition changes and compares risk assessments."""

    def __init__(self) -> None:
        self.rule_engine = RuleBasedRiskEngine()
        self.hybrid_engine = HybridRiskEngine()

    def simulate(
        self,
        baseline_features: Dict[str, Any],
        selected_interventions: List[str],
        segment_id: str | None = None,
        include_ml_sensitivity: bool = True,
    ) -> Dict[str, Any]:
        baseline_rule = self.rule_engine.assess(baseline_features, segment_id=segment_id)
        simulated_features = dict(baseline_features)
        applied_details: List[Dict[str, Any]] = []

        normalized_keys = [KEY_ALIASES.get(k, k) for k in selected_interventions]
        seen = set()

        for key in normalized_keys:
            if key in seen or key not in INTERVENTION_CATALOG:
                continue
            seen.add(key)
            info = INTERVENTION_CATALOG[key]

            if key == "improve_lighting":
                simulated_features["lighting_status"] = "Adequate"
            elif key == "repair_potholes":
                simulated_features["nearby_hazards_count"] = 0
                if simulated_features.get("surface_condition") == "Damaged":
                    simulated_features["surface_condition"] = "Fair"
            elif key == "install_signs":
                simulated_features["signage_quality"] = "Good"
            elif key == "improve_surface":
                simulated_features["surface_condition"] = "Good"
            elif key == "speed_management":
                cur_spd = int(simulated_features.get("posted_speed_kmh") or 60)
                simulated_features["posted_speed_kmh"] = max(40, cur_spd - 15)
            elif key == "improve_drainage":
                simulated_features["drainage_quality"] = "Good"
                cur_vis = simulated_features.get("visibility_m")
                cur_vis_f = float(cur_vis) if cur_vis is not None else 500.0
                simulated_features["visibility_m"] = max(cur_vis_f, 1400.0)
                cur_rain = float(simulated_features.get("rainfall_mm_hr") or 0.0)
                if cur_rain > 5.0:
                    simulated_features["rainfall_mm_hr"] = round(cur_rain * 0.65, 1)
            elif key == "add_safety_barriers":
                simulated_features["safety_barrier_status"] = "Adequate"
                cur_curv = float(simulated_features.get("curvature_index") or 0.3)
                # Barriers mitigate roadside run-off severity exposure on curves without changing physical radius
                simulated_features["curvature_index"] = round(max(0.10, cur_curv * 0.85), 3)

            applied_details.append({"key": key, **info})

        simulated_rule = self.rule_engine.assess(simulated_features, segment_id=segment_id)

        base_map = {c["factor"]: c["points"] for c in baseline_rule["contributing_factors"]}
        sim_map = {c["factor"]: c["points"] for c in simulated_rule["contributing_factors"]}
        changed_factors: List[Dict[str, Any]] = []
        for factor_name, b_pts in base_map.items():
            s_pts = sim_map.get(factor_name, b_pts)
            delta = round(s_pts - b_pts, 2)
            if abs(delta) > 0.01:
                changed_factors.append(
                    {
                        "factor": factor_name,
                        "before_points": b_pts,
                        "after_points": s_pts,
                        "delta_points": delta,
                    }
                )

        cost_rank = {"Low": 1, "Medium": 2, "High": 3}
        if applied_details:
            overall_cost = max(
                (d["cost_category"] for d in applied_details),
                key=lambda c: cost_rank.get(c, 1),
            )
            total_mid = sum(float(d["cost_mid_lakhs"]) for d in applied_details)
            cost_range_str = f"INR {round(total_mid * 0.7, 1)} – {round(total_mid * 1.35, 1)} Lakhs (Est.)"
            feasibility_summary = "; ".join(sorted({d["feasibility"] for d in applied_details}))
        else:
            overall_cost = "None"
            cost_range_str = "INR 0 Lakhs"
            feasibility_summary = "No intervention selected"

        ml_comparison = None
        if include_ml_sensitivity and self.hybrid_engine.ml_predictor.is_ready:
            ml_before = self.hybrid_engine.ml_predictor.predict(
                baseline_features, segment_id=segment_id, log_prediction=False
            )
            ml_after = self.hybrid_engine.ml_predictor.predict(
                simulated_features, segment_id=segment_id, log_prediction=False
            )
            ml_comparison = {
                "before_tier": ml_before.get("predicted_risk_tier"),
                "before_high_prob": ml_before.get("class_probabilities", {}).get("High"),
                "after_tier": ml_after.get("predicted_risk_tier"),
                "after_high_prob": ml_after.get("class_probabilities", {}).get("High"),
                "note": "Model sensitivity only; not causally validated crash reduction.",
            }

        score_delta = round(
            simulated_rule["assessment_score"] - baseline_rule["assessment_score"], 1
        )
        base_score = max(baseline_rule["assessment_score"], 1.0)
        expected_reduction_pct = round(max(0.0, (-score_delta / base_score) * 100.0), 1)

        return {
            "segment_id": segment_id,
            "scenario_label": "HYPOTHETICAL Model-Based Scenario Sensitivity (Not Causally Validated)",
            "baseline_assessment": baseline_rule,
            "simulated_assessment": simulated_rule,
            "score_delta": score_delta,
            "expected_risk_index_reduction_pct": expected_reduction_pct,
            "selected_interventions": applied_details,
            "changed_factors": changed_factors,
            "estimated_cost_category": overall_cost,
            "estimated_cost_range": cost_range_str,
            "implementation_feasibility": feasibility_summary,
            "ml_sensitivity": ml_comparison,
            "disclaimer": (
                "All simulated outcomes are HYPOTHETICAL under stated engineering assumptions. "
                "Heuristic/ML score changes do not prove real-world accident reduction."
            ),
        }
