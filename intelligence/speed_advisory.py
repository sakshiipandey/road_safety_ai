"""
ROADGUARD AI (Version 1.0) — Intelligent Contextual Speed Safety Advisory Engine.

IMPORTANT DISCLAIMERS:
- Generates non-binding preventive safety advisories ONLY.
- Does NOT issue legally enforceable speed limits.
- Does NOT claim to measure live vehicle speeds without a connected physical sensor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class SpeedAdvisoryEngine:
    """Context-aware speed safety advisory for rural roads and highways."""

    def generate_advisory(
        self,
        posted_speed_kmh: int,
        road_category: str = "State Highway",
        surface_condition: str = "Fair",
        weather_condition: str = "Clear",
        rainfall_mm_hr: float = 0.0,
        visibility_m: Optional[float] = 5000.0,
        curvature_index: float = 0.25,
        traffic_density_level: str = "Moderate",
    ) -> Dict[str, Any]:
        posted = max(20, min(130, int(posted_speed_kmh)))
        reduction_pct = 0.0
        alerts: List[str] = []
        factors: List[Dict[str, str]] = []

        # Surface condition penalty
        if surface_condition == "Damaged":
            reduction_pct += 0.25
            alerts.append("Severely damaged road surface increases stopping distance and loss-of-control risk.")
            factors.append({"factor": "Surface Condition", "detail": "Damaged pavement (-25% margin)"})
        elif surface_condition == "Poor":
            reduction_pct += 0.15
            alerts.append("Poor road surface reduces tire grip and ride stability.")
            factors.append({"factor": "Surface Condition", "detail": "Poor pavement (-15% margin)"})
        elif surface_condition == "Fair":
            reduction_pct += 0.05
            factors.append({"factor": "Surface Condition", "detail": "Fair pavement (-5% margin)"})

        # Weather & rainfall penalty
        if weather_condition == "Heavy Rain" or rainfall_mm_hr >= 10.0:
            reduction_pct += 0.25
            alerts.append("Heavy rainfall creates hydroplaning hazard and reduced braking efficiency.")
            factors.append({"factor": "Weather / Rain", "detail": f"Heavy Rain ({rainfall_mm_hr:.1f} mm/hr)"})
        elif weather_condition == "Light Rain" or rainfall_mm_hr >= 1.5:
            reduction_pct += 0.12
            alerts.append("Wet pavement requires extended following distance.")
            factors.append({"factor": "Weather / Rain", "detail": f"Light Rain ({rainfall_mm_hr:.1f} mm/hr)"})
        elif weather_condition == "Fog":
            reduction_pct += 0.30
            alerts.append("Fog conditions severely restrict forward reaction distance.")
            factors.append({"factor": "Weather / Fog", "detail": "Dense/Patchy Fog (-30% margin)"})

        # Visibility check
        if visibility_m is not None:
            if visibility_m < 300:
                reduction_pct += 0.20
                alerts.append(f"Critically low visibility ({int(visibility_m)} m). Use fog lamps and extra caution.")
                factors.append({"factor": "Visibility", "detail": f"{int(visibility_m)} m (<300 m critical)"})
            elif visibility_m < 800:
                reduction_pct += 0.10
                alerts.append(f"Reduced visibility ({int(visibility_m)} m).")
                factors.append({"factor": "Visibility", "detail": f"{int(visibility_m)} m (<800 m)"})

        # Curvature check
        if curvature_index >= 0.70:
            reduction_pct += 0.22
            alerts.append("Sharp curve geometry ahead; decelerate well before curve entry.")
            factors.append({"factor": "Curvature", "detail": f"Sharp bend (index {curvature_index:.2f})"})
        elif curvature_index >= 0.45:
            reduction_pct += 0.12
            alerts.append("Moderate-to-sharp road curvature requires cautious speed control.")
            factors.append({"factor": "Curvature", "detail": f"Curved geometry (index {curvature_index:.2f})"})

        # Rural road width / mixed traffic context
        if road_category in ("Village Road", "Major District Road") and traffic_density_level == "High":
            reduction_pct += 0.08
            alerts.append("Mixed rural traffic (pedestrians, two-wheelers, agricultural vehicles) on narrow corridor.")
            factors.append({"factor": "Corridor Context", "detail": f"{road_category} with high traffic"})

        reduction_pct = min(0.55, reduction_pct)
        raw_cautionary = posted * (1.0 - reduction_pct)
        # Round down to nearest 5 km/h, floor at 20 km/h
        cautionary_kmh = max(20, int((raw_cautionary // 5) * 5))
        cautionary_kmh = min(posted, cautionary_kmh)

        if reduction_pct >= 0.35:
            advisory_level = "Severe Hazard Caution"
            headline = "Substantially reduce speed below posted limit due to compounding hazards."
        elif reduction_pct >= 0.20:
            advisory_level = "Elevated Caution"
            headline = "Reduce speed and increase following distance for adverse road/weather conditions."
        elif reduction_pct >= 0.08:
            advisory_level = "Moderate Caution"
            headline = "Maintain defensive speed within posted limit and monitor upcoming curves."
        else:
            advisory_level = "Normal Caution"
            headline = "Conditions appear favorable; adhere strictly to the posted legal speed limit."

        return {
            "posted_speed_kmh": posted,
            "suggested_cautionary_max_kmh": cautionary_kmh,
            "suggested_reduction_kmh": posted - cautionary_kmh,
            "advisory_level": advisory_level,
            "headline_warning": headline,
            "adverse_condition_alerts": alerts,
            "contributing_factors": factors,
            "compliance_note": (
                "Always obey applicable posted legal speed limits, traffic signs, and local road rules. "
                "This advisory is a non-binding informational aid and does NOT measure live vehicle speed."
            ),
        }
