"""
ROADGUARD AI (Version 1.0) — Engine 1: Multi-Factor Road Risk Intelligence Engine.

Combines:
1. Transparent Rule-Based Heuristic Risk Assessment (always available, fully auditable).
2. Supervised ML Prediction + Local Explainability (when trained artifacts exist).

SCIENTIFIC DISCLAIMER:
The rule-based score (0-100) is a transparent heuristic decision-support index, NOT
a statistically calibrated accident probability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from ml.inference.predictor import MLRiskPredictor


@dataclass
class RiskFactorContribution:
    factor: str
    domain: str
    observed_value: Any
    points: float
    max_points: float
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RuleBasedRiskEngine:
    """Transparent, deterministic multi-factor road infrastructure risk engine."""

    EXPECTED_FIELDS = (
        "road_category",
        "surface_condition",
        "road_width_m",
        "curvature_index",
        "intersection_density",
        "gradient_pct",
        "lighting_status",
        "signage_quality",
        "rainfall_mm_hr",
        "temperature_c",
        "humidity_pct",
        "wind_speed_kmh",
        "visibility_m",
        "weather_condition",
        "posted_speed_kmh",
        "traffic_density_level",
        "nearby_hazards_count",
        "historical_incident_count",
    )

    def assess(
        self,
        features: Dict[str, Any],
        segment_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        contributions: List[RiskFactorContribution] = []
        missing_factors: List[str] = []

        for field in self.EXPECTED_FIELDS:
            val = features.get(field)
            if val is None or val == "":
                missing_factors.append(field)

        completeness_pct = round(
            ((len(self.EXPECTED_FIELDS) - len(missing_factors)) / len(self.EXPECTED_FIELDS))
            * 100.0,
            1,
        )

        # --- A. ROAD INFRASTRUCTURE (max ~45 pts) ---
        surface = str(features.get("surface_condition") or "Fair")
        surface_map = {"Good": 2.0, "Fair": 8.0, "Poor": 16.0, "Damaged": 22.0}
        surface_pts = surface_map.get(surface, 8.0)
        contributions.append(
            RiskFactorContribution(
                factor="Road Surface Condition",
                domain="Infrastructure",
                observed_value=surface,
                points=surface_pts,
                max_points=22.0,
                rationale=f"{surface} pavement affects braking traction and stability.",
            )
        )

        curvature = float(features.get("curvature_index") if features.get("curvature_index") is not None else 0.3)
        curvature = max(0.0, min(1.0, curvature))
        curv_pts = round(curvature * 14.0, 2)
        contributions.append(
            RiskFactorContribution(
                factor="Road Curvature",
                domain="Infrastructure",
                observed_value=round(curvature, 3),
                points=curv_pts,
                max_points=14.0,
                rationale="Higher geometric curvature increases lateral demand and sight-distance constraints.",
            )
        )

        lighting = str(features.get("lighting_status") or "Partial")
        light_map = {"Adequate": 0.5, "Partial": 5.0, "None": 10.0}
        light_pts = light_map.get(lighting, 5.0)
        contributions.append(
            RiskFactorContribution(
                factor="Road Lighting",
                domain="Infrastructure",
                observed_value=lighting,
                points=light_pts,
                max_points=10.0,
                rationale=f"{lighting} illumination impacts nighttime hazard recognition.",
            )
        )

        signage = str(features.get("signage_quality") or "Fair")
        sign_map = {"Good": 0.0, "Fair": 3.0, "Inadequate": 7.0, "Missing": 10.0}
        sign_pts = sign_map.get(signage, 3.0)
        contributions.append(
            RiskFactorContribution(
                factor="Road Signage Quality",
                domain="Infrastructure",
                observed_value=signage,
                points=sign_pts,
                max_points=10.0,
                rationale=f"{signage} warning/regulatory signage alters driver anticipation.",
            )
        )

        inter_density = float(
            features.get("intersection_density")
            if features.get("intersection_density") is not None
            else 1.5
        )
        inter_pts = round(min(7.0, max(0.0, inter_density * 1.4)), 2)
        contributions.append(
            RiskFactorContribution(
                factor="Intersection Density",
                domain="Infrastructure",
                observed_value=round(inter_density, 2),
                points=inter_pts,
                max_points=7.0,
                rationale="Frequent junctions raise conflict-point exposure.",
            )
        )

        width = features.get("road_width_m")
        width_pts = 0.0
        if width is not None:
            w = float(width)
            if w < 5.0:
                width_pts = 5.0
            elif w < 6.5:
                width_pts = 2.5
        contributions.append(
            RiskFactorContribution(
                factor="Road Width",
                domain="Infrastructure",
                observed_value=width if width is not None else "Missing",
                points=width_pts,
                max_points=5.0,
                rationale="Narrow rural carriageways leave minimal recovery margin.",
            )
        )

        gradient = features.get("gradient_pct")
        grad_pts = 0.0
        if gradient is not None:
            g = abs(float(gradient))
            if g >= 6.0:
                grad_pts = 4.0
            elif g >= 3.5:
                grad_pts = 2.0
        contributions.append(
            RiskFactorContribution(
                factor="Road Gradient",
                domain="Infrastructure",
                observed_value=gradient if gradient is not None else "Missing",
                points=grad_pts,
                max_points=4.0,
                rationale="Steep grades lengthen stopping distances, especially for heavy vehicles.",
            )
        )

        # --- B. ENVIRONMENTAL (max ~22 pts) ---
        weather = str(features.get("weather_condition") or "Clear")
        rainfall = float(
            features.get("rainfall_mm_hr")
            if features.get("rainfall_mm_hr") is not None
            else 0.0
        )
        weather_map = {
            "Clear": 0.0,
            "Cloudy": 1.0,
            "Light Rain": 5.0,
            "Heavy Rain": 11.0,
            "Fog": 11.0,
        }
        weather_pts = weather_map.get(weather, 2.0) + min(4.0, rainfall * 0.15)
        weather_pts = round(min(14.0, weather_pts), 2)
        contributions.append(
            RiskFactorContribution(
                factor="Weather & Rainfall",
                domain="Environmental",
                observed_value=f"{weather} ({rainfall:.1f} mm/hr)",
                points=weather_pts,
                max_points=14.0,
                rationale="Precipitation and fog degrade friction and visual reaction time.",
            )
        )

        vis = features.get("visibility_m")
        vis_pts = 0.0
        if vis is not None:
            v = float(vis)
            if v < 300:
                vis_pts = 8.0
            elif v < 800:
                vis_pts = 4.5
            elif v < 1500:
                vis_pts = 2.0
        contributions.append(
            RiskFactorContribution(
                factor="Visibility Distance",
                domain="Environmental",
                observed_value=f"{vis:.0f} m" if vis is not None else "Missing",
                points=vis_pts,
                max_points=8.0,
                rationale="Reduced forward visibility limits safe braking sight distance.",
            )
        )

        # --- C. TRAFFIC & SPEED CONTEXT (max ~18 pts) ---
        speed = float(
            features.get("posted_speed_kmh")
            if features.get("posted_speed_kmh") is not None
            else 60.0
        )
        speed_pts = round(min(8.0, max(0.0, (speed - 40.0) * 0.14)), 2)
        if curvature >= 0.55 and speed >= 60:
            speed_pts = round(speed_pts + 5.0, 2)
        contributions.append(
            RiskFactorContribution(
                factor="Posted Speed & Alignment Match",
                domain="Traffic & Speed",
                observed_value=f"{int(speed)} km/h (curv {curvature:.2f})",
                points=speed_pts,
                max_points=13.0,
                rationale="High speed limits on curved or narrow segments elevate severity exposure.",
            )
        )

        hist_incidents = int(features.get("historical_incident_count") or 0)
        hist_pts = round(min(6.0, max(0, hist_incidents) * 1.3), 2)
        contributions.append(
            RiskFactorContribution(
                factor="Historical Incident Evidence",
                domain="Traffic & Speed",
                observed_value=hist_incidents,
                points=hist_pts,
                max_points=6.0,
                rationale="Documented prior incidents indicate recurring corridor vulnerability.",
            )
        )

        # --- D. LOCATION & NEARBY HAZARDS (max ~10 pts) ---
        hazards_count = int(features.get("nearby_hazards_count") or 0)
        haz_pts = round(min(10.0, max(0, hazards_count) * 2.5), 2)
        contributions.append(
            RiskFactorContribution(
                factor="Nearby Reported Hazards",
                domain="Location",
                observed_value=hazards_count,
                points=haz_pts,
                max_points=10.0,
                rationale="Active surface or signage defects reported near this segment.",
            )
        )

        raw_score = sum(c.points for c in contributions)
        assessment_score = round(min(100.0, max(0.0, raw_score)), 1)

        if assessment_score >= 62.0:
            risk_tier = "High"
        elif assessment_score >= 38.0:
            risk_tier = "Medium"
        else:
            risk_tier = "Low"

        # Confidence reflects data completeness and distance from tier thresholds
        boundary_dist = min(abs(assessment_score - 38.0), abs(assessment_score - 62.0))
        boundary_factor = min(1.0, boundary_dist / 12.0)
        confidence_score = round(
            0.65 * (completeness_pct / 100.0) + 0.35 * boundary_factor, 3
        )

        # Sort contributors by points descending
        sorted_contribs = sorted(contributions, key=lambda c: c.points, reverse=True)
        top_drivers = [c.to_dict() for c in sorted_contribs if c.points >= 4.0][:5]

        actions = self._build_preventive_actions(
            risk_tier=risk_tier,
            surface=surface,
            curvature=curvature,
            lighting=lighting,
            signage=signage,
            weather=weather,
            vis=vis,
            speed=speed,
            hazards_count=hazards_count,
        )

        return {
            "segment_id": segment_id,
            "assessment_mode": "rule_based",
            "risk_tier": risk_tier,
            "assessment_score": assessment_score,
            "data_completeness_pct": completeness_pct,
            "confidence_score": confidence_score,
            "uncertainty_note": (
                "High confidence in input completeness."
                if completeness_pct >= 85.0
                else "Partial input coverage; missing attributes reduce certainty."
            ),
            "contributing_factors": [c.to_dict() for c in sorted_contribs],
            "top_risk_drivers": top_drivers,
            "missing_factors": missing_factors,
            "recommended_actions": actions,
            "limitations": [
                "Heuristic risk score (0-100) is an explainable decision-support index, NOT a statistically calibrated accident probability.",
                "Live traffic speed telemetry is not connected; posted speed limit is used as contextual input.",
            ],
        }

    @staticmethod
    def _build_preventive_actions(
        risk_tier: str,
        surface: str,
        curvature: float,
        lighting: str,
        signage: str,
        weather: str,
        vis: Optional[float],
        speed: float,
        hazards_count: int,
    ) -> List[str]:
        actions: List[str] = []
        if risk_tier == "High":
            actions.append("Schedule priority engineering field inspection.")
        if surface in ("Poor", "Damaged"):
            actions.append("Evaluate road-surface patching, resurfacing, and shoulder drainage.")
        if curvature >= 0.55:
            actions.append("Install/verify high-visibility chevron curve alignment boards and rumble strips.")
        if signage in ("Missing", "Inadequate"):
            actions.append("Restore or upgrade retro-reflective regulatory and warning signage.")
        if lighting in ("None", "Partial"):
            actions.append("Assess solar street lighting or retro-reflective delineator studs.")
        if weather in ("Heavy Rain", "Fog") or (vis is not None and vis < 500):
            actions.append("Issue adverse-weather speed caution advisory and fog/drainage checks.")
        if curvature >= 0.55 and speed >= 60:
            actions.append("Review posted advisory speed limit ahead of curve approach.")
        if hazards_count > 0:
            actions.append("Verify and resolve active citizen/inspector hazard reports on corridor.")
        if not actions:
            actions.append("Maintain routine periodic safety inspection schedule.")
        return actions


class HybridRiskEngine:
    """Combines transparent rule-based assessment with supervised ML prediction + XAI."""

    def __init__(self) -> None:
        self.rule_engine = RuleBasedRiskEngine()
        self.ml_predictor = MLRiskPredictor()

    def assess(
        self,
        features: Dict[str, Any],
        segment_id: Optional[str] = None,
        log_ml: bool = True,
    ) -> Dict[str, Any]:
        rule_result = self.rule_engine.assess(features, segment_id=segment_id)
        ml_result = (
            self.ml_predictor.predict(features, segment_id=segment_id, log_prediction=log_ml)
            if self.ml_predictor.is_ready
            else {"available": False}
        )
        return {
            "segment_id": segment_id,
            "rule_based": rule_result,
            "ml_supervised": ml_result,
            "agreement": (
                rule_result["risk_tier"] == ml_result.get("predicted_risk_tier")
                if ml_result.get("available")
                else None
            ),
        }
