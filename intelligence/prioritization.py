"""
ROADGUARD AI (Version 1.0) — Engine 6: Road Safety Action Prioritization Engine.

Ranks road segments for authority inspection using a transparent multi-criteria
framework (not an arbitrary single risk score).
"""

from __future__ import annotations

from typing import Any, Dict, List

from intelligence.risk_engine import RuleBasedRiskEngine


class ActionPrioritizationEngine:
    """
    Authority-focused inspection & intervention prioritization engine.

    Composite Priority Score (0-100):
    - 35% Multi-factor Risk Assessment Score
    - 20% Corroborating Evidence (verified hazard reports + incident evidence)
    - 20% Infrastructure Condition Deficit (surface, signage, lighting gaps)
    - 15% Quick-Win Intervention Feasibility
    - 10% Data Completeness & Confidence
    """

    def __init__(self) -> None:
        self.risk_engine = RuleBasedRiskEngine()

    def rank_segments(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ranked: List[Dict[str, Any]] = []

        for seg in segments:
            seg_id = seg.get("segment_id", "UNKNOWN")
            risk = self.risk_engine.assess(seg, segment_id=seg_id)
            risk_score = float(risk["assessment_score"])

            verified_hazards = int(seg.get("verified_hazards_count", seg.get("nearby_hazards_count", 0)) or 0)
            pending_hazards = int(seg.get("pending_hazards_count", 0) or 0)
            incidents = int(seg.get("historical_incident_count", 0) or 0)

            evidence_score = min(
                100.0,
                verified_hazards * 20.0 + pending_hazards * 8.0 + incidents * 12.0,
            )

            # Infrastructure deficit score (0-100)
            surface = str(seg.get("surface_condition", "Fair"))
            signage = str(seg.get("signage_quality", "Fair"))
            lighting = str(seg.get("lighting_status", "Partial"))
            infra_deficit = (
                {"Good": 5.0, "Fair": 30.0, "Poor": 70.0, "Damaged": 95.0}.get(surface, 30.0) * 0.45
                + {"Good": 0.0, "Fair": 25.0, "Inadequate": 70.0, "Missing": 100.0}.get(signage, 25.0) * 0.30
                + {"Adequate": 0.0, "Partial": 50.0, "None": 90.0}.get(lighting, 50.0) * 0.25
            )

            # Intervention feasibility (quick-win signage/speed/clearance boosts score)
            quick_win_potential = 40.0
            if signage in ("Missing", "Inadequate"):
                quick_win_potential += 30.0
            if float(seg.get("curvature_index") or 0.0) >= 0.55 and int(seg.get("posted_speed_kmh") or 60) >= 60:
                quick_win_potential += 20.0
            if verified_hazards > 0:
                quick_win_potential += 10.0
            feasibility_score = min(100.0, quick_win_potential)

            data_confidence_pct = round(risk["confidence_score"] * 100.0, 1)

            priority_score = round(
                0.35 * risk_score
                + 0.20 * evidence_score
                + 0.20 * infra_deficit
                + 0.15 * feasibility_score
                + 0.10 * data_confidence_pct,
                1,
            )

            if priority_score >= 68.0:
                priority_category = "Critical"
            elif priority_score >= 50.0:
                priority_category = "High"
            elif priority_score >= 34.0:
                priority_category = "Medium"
            else:
                priority_category = "Low"

            top_drivers = [d["factor"] for d in risk["top_risk_drivers"][:3]]
            reason_parts = []
            if risk_score >= 60:
                reason_parts.append(f"elevated multi-factor risk ({risk_score}/100)")
            if verified_hazards > 0 or incidents > 0:
                reason_parts.append(
                    f"corroborated by {verified_hazards} verified hazard(s) and {incidents} prior incident record(s)"
                )
            if infra_deficit >= 55:
                reason_parts.append("significant infrastructure deficit")
            if not reason_parts:
                reason_parts.append("routine corridor monitoring metrics")

            ranked.append(
                {
                    "segment_id": seg_id,
                    "name": seg.get("name", seg_id),
                    "region": seg.get("region", "Unspecified"),
                    "road_category": seg.get("road_category", "Unknown"),
                    "priority_score": priority_score,
                    "priority_category": priority_category,
                    "risk_tier": risk["risk_tier"],
                    "risk_score": risk_score,
                    "reason_for_prioritization": "; ".join(reason_parts).capitalize() + ".",
                    "main_contributing_factors": top_drivers,
                    "recommended_inspection": risk["recommended_actions"][0]
                    if risk["recommended_actions"]
                    else "Routine field verification",
                    "all_recommended_actions": risk["recommended_actions"],
                    "supporting_evidence": {
                        "verified_hazards": verified_hazards,
                        "pending_hazards": pending_hazards,
                        "historical_incidents": incidents,
                        "infrastructure_deficit_score": round(infra_deficit, 1),
                        "feasibility_score": round(feasibility_score, 1),
                    },
                    "data_completeness_pct": risk["data_completeness_pct"],
                    "data_confidence_pct": data_confidence_pct,
                }
            )

        ranked.sort(key=lambda r: r["priority_score"], reverse=True)
        for idx, item in enumerate(ranked, start=1):
            item["rank"] = idx
        return ranked
