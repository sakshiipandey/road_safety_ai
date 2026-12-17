"""
ROADGUARD AI (Version 1.0) — Engine 5: What-If Road Safety Intervention Simulator.

SCIENTIFIC DISCLAIMER:
Outputs represent hypothetical model-based scenario sensitivity, NOT causally
validated crash reduction percentages.
"""

from __future__ import annotations

from typing import Any, Dict, List

from intelligence.risk_engine import HybridRiskEngine, RuleBasedRiskEngine

INTERVENTION_CATALOG: Dict[str, Dict[str, Any]] = {
    "improve_surface": {
        "label": "Resurface & Repair Road Pavement",
        "cost_category": "High",
        "feasibility": "Medium-Term (Engineering Works)",
        "assumption": "Assumes damaged/poor pavement is rehabilitated to 'Good' condition.",
    },
    "upgrade_signage": {
        "label": "Install / Upgrade Warning & Curve Signage",
        "cost_category": "Low",
        "feasibility": "High (Quick Win, 1-2 Weeks)",
        "assumption": "Assumes missing or faded warning boards are replaced with retro-reflective signage.",
    },
    "improve_lighting": {
        "label": "Install / Upgrade Corridor Lighting",
        "cost_category": "Medium",
        "feasibility": "Moderate (4-8 Weeks)",
        "assumption": "Assumes unlit or partially lit conflict zones receive adequate solar/grid illumination.",
    },
    "address_visibility": {
        "label": "Clear Sightline Obstructions & Shoulder Drainage",
        "cost_category": "Low",
        "feasibility": "High (Quick Win)",
        "assumption": "Models improved effective forward sight distance (+400 m minimum buffer) and drainage clearance.",
    },
    "speed_management": {
        "label": "Implement Speed Management & Calming Measures",
        "cost_category": "Medium",
        "feasibility": "High (Traffic Engineering)",
        "assumption": "Models lowering advisory/posted speed by 15 km/h (floor 40 km/h) with rumble strips/chicanes.",
    },
    "inspection_hazard_resolution": {
        "label": "Resolve Active Hazards & Expand Inspection Coverage",
        "cost_category": "Low",
        "feasibility": "High (Operational)",
        "assumption": "Assumes reported nearby road hazards are inspected and cleared.",
    },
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

        for key in selected_interventions:
            if key not in INTERVENTION_CATALOG:
                continue
            info = INTERVENTION_CATALOG[key]
            if key == "improve_surface":
                simulated_features["surface_condition"] = "Good"
            elif key == "upgrade_signage":
                simulated_features["signage_quality"] = "Good"
            elif key == "improve_lighting":
                simulated_features["lighting_status"] = "Adequate"
            elif key == "address_visibility":
                cur_vis = simulated_features.get("visibility_m")
                cur_vis_f = float(cur_vis) if cur_vis is not None else 500.0
                simulated_features["visibility_m"] = max(cur_vis_f, 1600.0)
            elif key == "speed_management":
                cur_spd = int(simulated_features.get("posted_speed_kmh") or 60)
                simulated_features["posted_speed_kmh"] = max(40, cur_spd - 15)
            elif key == "inspection_hazard_resolution":
                simulated_features["nearby_hazards_count"] = 0

            applied_details.append({"key": key, **info})

        simulated_rule = self.rule_engine.assess(simulated_features, segment_id=segment_id)

        # Factor-by-factor score delta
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

        # Aggregate cost tier & feasibility
        cost_rank = {"Low": 1, "Medium": 2, "High": 3}
        if applied_details:
            overall_cost = max(
                (d["cost_category"] for d in applied_details),
                key=lambda c: cost_rank.get(c, 1),
            )
            feasibility_summary = "; ".join(
                sorted({d["feasibility"] for d in applied_details})
            )
        else:
            overall_cost = "None"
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

        return {
            "segment_id": segment_id,
            "scenario_label": "Hypothetical Model-Based Scenario Sensitivity (Not Causally Validated)",
            "baseline_assessment": baseline_rule,
            "simulated_assessment": simulated_rule,
            "score_delta": score_delta,
            "selected_interventions": applied_details,
            "changed_factors": changed_factors,
            "estimated_cost_category": overall_cost,
            "implementation_feasibility": feasibility_summary,
            "ml_sensitivity": ml_comparison,
            "disclaimer": (
                "Simulated changes reflect heuristic/ML model sensitivity to modified inputs. "
                "They do not prove real-world accident reductions without local engineering evaluation."
            ),
        }
