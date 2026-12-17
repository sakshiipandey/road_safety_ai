"""
ROADGUARD AI 2.0 — Phase 3: SafeRoute AI Intelligent Route Safety Engine.

Constructs a NetworkX road-corridor graph linking regional hubs and monitored road
segments, evaluates alternative paths via configurable risk-aware cost functions,
and recommends:
1. Fastest Route
2. Safest Available Route
3. Balanced Route

SCIENTIFIC DISCLAIMER:
No route is guaranteed safe. Safety scores represent comparative infrastructure,
weather, active hazard, and historical incident exposure estimates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from geospatial.geometry_features import haversine_km

# Regional corridor network nodes (Karnataka Rural & Highway Corridors)
CORRIDOR_HUBS: Dict[str, Tuple[float, float]] = {
    "Bengaluru (City Hub)": (12.9716, 77.5946),
    "Devanahalli (NH-44)": (13.2474, 77.7131),
    "Chikkaballapur (VR-08)": (13.4355, 77.7315),
    "Kolar (MDR-14)": (13.1362, 78.1291),
    "Tumakuru (SH-03)": (13.3392, 77.1139),
    "Ramanagara (MDR-22)": (12.7209, 77.2799),
    "Mandya (SH-17)": (12.5218, 76.8951),
    "Hassan (NH-48)": (12.8352, 75.7724),
    "Sakleshpur (NH-75)": (12.9442, 75.7866),
    "Chengalpattu (SH-49 ECR)": (12.6208, 80.1945),
    "Raigad / Poladpur (NH-66)": (17.9125, 73.4712),
}

# Directed/undirected corridor links mapping to monitored segments where applicable
CORRIDOR_EDGES: List[Dict[str, Any]] = [
    {"u": "Bengaluru (City Hub)", "v": "Devanahalli (NH-44)", "segment_id": "RG-NH44-004", "speed_kmh": 85},
    {"u": "Devanahalli (NH-44)", "v": "Chikkaballapur (VR-08)", "segment_id": "RG-VR-005", "speed_kmh": 40},
    {"u": "Bengaluru (City Hub)", "v": "Kolar (MDR-14)", "segment_id": "RG-MDR-003", "speed_kmh": 55},
    {"u": "Devanahalli (NH-44)", "v": "Kolar (MDR-14)", "segment_id": "RG-MDR-003", "speed_kmh": 55},
    {"u": "Bengaluru (City Hub)", "v": "Tumakuru (SH-03)", "segment_id": "RG-SH03-006", "speed_kmh": 75},
    {"u": "Chikkaballapur (VR-08)", "v": "Tumakuru (SH-03)", "segment_id": "RG-SH03-006", "speed_kmh": 60},
    {"u": "Bengaluru (City Hub)", "v": "Ramanagara (MDR-22)", "segment_id": "RG-MDR-008", "speed_kmh": 60},
    {"u": "Ramanagara (MDR-22)", "v": "Mandya (SH-17)", "segment_id": "RG-SH17-002", "speed_kmh": 65},
    {"u": "Tumakuru (SH-03)", "v": "Mandya (SH-17)", "segment_id": "RG-SH17-002", "speed_kmh": 65},
    {"u": "Mandya (SH-17)", "v": "Hassan (NH-48)", "segment_id": "RG-NH48-001", "speed_kmh": 55},
    {"u": "Tumakuru (SH-03)", "v": "Hassan (NH-48)", "segment_id": "RG-SH03-006", "speed_kmh": 70},
    {"u": "Hassan (NH-48)", "v": "Sakleshpur (NH-75)", "segment_id": "RG-NH75-007", "speed_kmh": 50},
    {"u": "Mandya (SH-17)", "v": "Sakleshpur (NH-75)", "segment_id": "RG-NH75-007", "speed_kmh": 55},
    {"u": "Tumakuru (SH-03)", "v": "Sakleshpur (NH-75)", "segment_id": "RG-NH48-001", "speed_kmh": 58},
    {"u": "Kolar (MDR-14)", "v": "Chengalpattu (SH-49 ECR)", "segment_id": "RG-TN49-011", "speed_kmh": 68},
    {"u": "Bengaluru (City Hub)", "v": "Chengalpattu (SH-49 ECR)", "segment_id": "RG-TN49-011", "speed_kmh": 70},
    {"u": "Tumakuru (SH-03)", "v": "Raigad / Poladpur (NH-66)", "segment_id": "RG-MH66-009", "speed_kmh": 60},
    {"u": "Sakleshpur (NH-75)", "v": "Raigad / Poladpur (NH-66)", "segment_id": "RG-MH66-009", "speed_kmh": 55},
]

TRAVEL_MODE_MODIFIERS: Dict[str, Dict[str, float]] = {
    "Car / SUV": {"speed_factor": 1.0, "weather_mult": 1.0, "surface_mult": 1.0},
    "Two-Wheeler": {"speed_factor": 0.90, "weather_mult": 1.35, "surface_mult": 1.30},
    "Heavy Commercial Vehicle": {"speed_factor": 0.78, "weather_mult": 1.15, "surface_mult": 1.25},
    "Emergency / Ambulance": {"speed_factor": 1.12, "weather_mult": 1.10, "surface_mult": 1.05},
}


class SafeRouteEngine:
    """Risk-aware multi-criteria NetworkX route recommender."""

    def __init__(self, segments: List[Dict[str, Any]], hazards: List[Dict[str, Any]] | None = None) -> None:
        self.segments_by_id = {s["segment_id"]: s for s in segments}
        self.hazards = hazards or []
        self.graph = self._build_graph()

    @staticmethod
    def available_locations() -> List[str]:
        return list(CORRIDOR_HUBS.keys())

    @staticmethod
    def available_travel_modes() -> List[str]:
        return list(TRAVEL_MODE_MODIFIERS.keys())

    def _build_graph(self) -> nx.Graph:
        g = nx.Graph()
        for hub, (lat, lon) in CORRIDOR_HUBS.items():
            g.add_node(hub, lat=lat, lon=lon)

        for edge in CORRIDOR_EDGES:
            u, v = edge["u"], edge["v"]
            lat1, lon1 = CORRIDOR_HUBS[u]
            lat2, lon2 = CORRIDOR_HUBS[v]
            # Road factor ~1.18x great-circle distance
            dist_km = round(haversine_km(lat1, lon1, lat2, lon2) * 1.18, 2)
            seg = self.segments_by_id.get(edge["segment_id"], {})

            infra_risk = float(seg.get("risk_score", 45.0))
            rain = float(seg.get("rainfall_mm_hr", 0.0) or 0.0)
            vis = float(seg.get("visibility_m") if seg.get("visibility_m") is not None else 5000.0)
            weather_exp = min(100.0, rain * 3.5 + (45.0 if vis < 500 else (20.0 if vis < 1200 else 0.0)))
            inc_exp = min(100.0, float(seg.get("historical_incident_count", 0) or 0) * 16.0)

            seg_haz = sum(
                1
                for h in self.hazards
                if h.get("segment_id") == edge["segment_id"]
                and h.get("verification_status") in ("verified", "pending")
            )
            haz_exp = min(100.0, max(float(seg.get("nearby_hazards_count", 0) or 0), seg_haz) * 22.0)

            g.add_edge(
                u,
                v,
                segment_id=edge["segment_id"],
                segment_name=seg.get("name", f"{u} - {v}"),
                distance_km=dist_km,
                base_speed_kmh=float(seg.get("posted_speed_kmh") or edge["speed_kmh"]),
                infra_risk=round(infra_risk, 1),
                weather_exposure=round(weather_exp, 1),
                incident_exposure=round(inc_exp, 1),
                hazard_exposure=round(haz_exp, 1),
                surface_condition=seg.get("surface_condition", "Fair"),
                curvature_index=float(seg.get("curvature_index", 0.25)),
            )
        return g

    def recommend_routes(
        self,
        origin: str,
        destination: str,
        travel_mode: str = "Car / SUV",
        risk_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute Fastest, Safest Available, and Balanced routes between origin and destination."""
        if origin not in self.graph or destination not in self.graph:
            raise ValueError("Invalid origin or destination hub.")
        if origin == destination:
            raise ValueError("Origin and destination must be different locations.")

        mode_cfg = TRAVEL_MODE_MODIFIERS.get(travel_mode, TRAVEL_MODE_MODIFIERS["Car / SUV"])

        profiles = {
            "Fastest Route": {"time": 1.00, "infra": 0.00, "weather": 0.00, "incident": 0.00, "hazard": 0.00},
            "Safest Available Route": risk_weights or {
                "time": 0.15,
                "infra": 0.35,
                "weather": 0.22,
                "incident": 0.14,
                "hazard": 0.14,
            },
            "Balanced Route": {"time": 0.50, "infra": 0.22, "weather": 0.13, "incident": 0.08, "hazard": 0.07},
        }

        recommended: Dict[str, Any] = {}
        for label, w in profiles.items():
            path = self._shortest_path_weighted(origin, destination, w, mode_cfg)
            recommended[label] = self._evaluate_path(label, path, mode_cfg)

        return {
            "origin": origin,
            "destination": destination,
            "travel_mode": travel_mode,
            "routes": recommended,
            "disclaimer": (
                "No route is guaranteed safe. Safety scores reflect comparative corridor "
                "infrastructure, weather exposure, reported hazards, and prior incident evidence."
            ),
        }

    def _shortest_path_weighted(
        self,
        origin: str,
        destination: str,
        weights: Dict[str, float],
        mode_cfg: Dict[str, float],
    ) -> List[str]:
        def edge_cost(u: str, v: str, data: Dict[str, Any]) -> float:
            dist = float(data["distance_km"])
            eff_speed = max(20.0, float(data["base_speed_kmh"]) * mode_cfg["speed_factor"])
            time_min = (dist / eff_speed) * 60.0
            norm_time = time_min / 60.0  # ~1.0 per hour
            risk_term = (
                weights.get("infra", 0.3) * (data["infra_risk"] / 100.0) * mode_cfg["surface_mult"]
                + weights.get("weather", 0.2) * (data["weather_exposure"] / 100.0) * mode_cfg["weather_mult"]
                + weights.get("incident", 0.15) * (data["incident_exposure"] / 100.0)
                + weights.get("hazard", 0.15) * (data["hazard_exposure"] / 100.0)
            )
            return max(0.01, weights.get("time", 0.5) * norm_time + risk_term * (dist / 35.0))

        return nx.shortest_path(self.graph, source=origin, target=destination, weight=edge_cost)

    def _evaluate_path(
        self,
        route_label: str,
        path: List[str],
        mode_cfg: Dict[str, float],
    ) -> Dict[str, Any]:
        total_dist = 0.0
        total_time_min = 0.0
        weighted_infra = 0.0
        weighted_weather = 0.0
        weighted_incident = 0.0
        weighted_hazard = 0.0
        segments_detail: List[Dict[str, Any]] = []
        coords: List[List[float]] = []

        for idx in range(len(path) - 1):
            u, v = path[idx], path[idx + 1]
            edge = self.graph[u][v]
            dist = float(edge["distance_km"])
            eff_speed = max(20.0, float(edge["base_speed_kmh"]) * mode_cfg["speed_factor"])
            # Slow down slightly in poor weather/surface
            weather_slow = 1.0 + (edge["weather_exposure"] / 350.0)
            seg_time = (dist / eff_speed) * 60.0 * weather_slow

            total_dist += dist
            total_time_min += seg_time
            weighted_infra += edge["infra_risk"] * dist
            weighted_weather += edge["weather_exposure"] * dist
            weighted_incident += edge["incident_exposure"] * dist
            weighted_hazard += edge["hazard_exposure"] * dist

            segments_detail.append(
                {
                    "from": u,
                    "to": v,
                    "segment_id": edge["segment_id"],
                    "segment_name": edge["segment_name"],
                    "distance_km": dist,
                    "est_time_min": round(seg_time, 1),
                    "infra_risk": edge["infra_risk"],
                    "weather_exposure": edge["weather_exposure"],
                    "hazard_exposure": edge["hazard_exposure"],
                }
            )
            coords.append([CORRIDOR_HUBS[u][0], CORRIDOR_HUBS[u][1]])
        coords.append([CORRIDOR_HUBS[path[-1]][0], CORRIDOR_HUBS[path[-1]][1]])

        denom = max(total_dist, 1.0)
        avg_infra = round((weighted_infra / denom) * mode_cfg["surface_mult"], 1)
        avg_weather = round((weighted_weather / denom) * mode_cfg["weather_mult"], 1)
        avg_incident = round(weighted_incident / denom, 1)
        avg_hazard = round(weighted_hazard / denom, 1)

        composite_exposure = min(
            100.0,
            0.40 * avg_infra + 0.25 * avg_weather + 0.20 * avg_incident + 0.15 * avg_hazard,
        )
        overall_safety_score = round(max(5.0, 100.0 - composite_exposure), 1)

        high_risk_hops = [s for s in segments_detail if s["infra_risk"] >= 60.0 or s["weather_exposure"] >= 50.0]
        if high_risk_hops:
            hop_names = ", ".join(f"{h['segment_id']} ({h['from']}->{h['to']})" for h in high_risk_hops[:2])
            explanation = (
                f"{route_label} traverses {len(segments_detail)} corridor leg(s). "
                f"Primary risk exposure comes from {hop_names} "
                f"(avg infra risk {avg_infra}/100, weather exposure {avg_weather}/100)."
            )
        else:
            explanation = (
                f"{route_label} avoids severe infrastructure & monsoon hazard legs "
                f"(avg infra risk {avg_infra}/100, weather exposure {avg_weather}/100)."
            )

        return {
            "route_type": route_label,
            "path": path,
            "coordinates": coords,
            "distance_km": round(total_dist, 1),
            "estimated_time_min": round(total_time_min, 1),
            "infrastructure_risk": min(100.0, avg_infra),
            "weather_exposure": min(100.0, avg_weather),
            "historical_incident_exposure": avg_incident,
            "road_hazard_exposure": avg_hazard,
            "overall_safety_score": overall_safety_score,
            "explanation": explanation,
            "legs": segments_detail,
        }
