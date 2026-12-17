"""
ROADGUARD AI (Version 1.0) — Geospatial Geometry & Network Feature Calculations.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two WGS84 points in kilometers."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def compute_polyline_length_km(coords: Sequence[Sequence[float]]) -> float:
    """Compute total length in km along a sequence of [lat, lon] points."""
    if not coords or len(coords) < 2:
        return 0.0
    total = 0.0
    for i in range(len(coords) - 1):
        total += haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
    return round(total, 4)


def _bearing_deg(p1: Sequence[float], p2: Sequence[float]) -> float:
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    d_lon = lon2 - lon1
    x = math.sin(d_lon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def compute_curvature_index(coords: Sequence[Sequence[float]]) -> Dict[str, float]:
    """
    Estimate road curvature index (0.0 to 1.0) and sinuosity from LineString coordinates.
    Uses cumulative absolute bearing change normalized by path length plus sinuosity.
    """
    if not coords or len(coords) < 3:
        return {"curvature_index": 0.1, "sinuosity": 1.0, "max_turn_deg": 0.0}

    path_len_km = compute_polyline_length_km(coords)
    chord_km = haversine_km(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])
    sinuosity = (path_len_km / chord_km) if chord_km > 1e-4 else 1.0

    turn_angles: List[float] = []
    for i in range(len(coords) - 2):
        b1 = _bearing_deg(coords[i], coords[i + 1])
        b2 = _bearing_deg(coords[i + 1], coords[i + 2])
        diff = abs(b2 - b1)
        if diff > 180.0:
            diff = 360.0 - diff
        turn_angles.append(diff)

    total_turn = sum(turn_angles)
    max_turn = max(turn_angles) if turn_angles else 0.0
    # Degrees turned per km; 120 deg/km or sharp >45 deg hairpin approaches high curvature
    turn_per_km = total_turn / max(path_len_km, 0.1)
    norm_turn = min(1.0, turn_per_km / 180.0)
    norm_max = min(1.0, max_turn / 90.0)
    norm_sin = min(1.0, max(0.0, (sinuosity - 1.0) / 0.5))

    curvature_index = round(
        float(np.clip(0.50 * norm_turn + 0.30 * norm_max + 0.20 * norm_sin, 0.0, 1.0)),
        3,
    )
    return {
        "curvature_index": curvature_index,
        "sinuosity": round(sinuosity, 3),
        "max_turn_deg": round(max_turn, 1),
    }


def compute_intersection_density(
    segments_coords: List[Sequence[Sequence[float]]],
    radius_km: float = 1.0,
) -> Dict[int, float]:
    """
    Build a NetworkX graph of rounded coordinate nodes to identify shared
    junctions (degree >= 3) and compute nearby intersection density per km^2.
    """
    graph = nx.Graph()
    seg_midpoints: List[Tuple[float, float]] = []

    for coords in segments_coords:
        if not coords:
            seg_midpoints.append((0.0, 0.0))
            continue
        mid = coords[len(coords) // 2]
        seg_midpoints.append((mid[0], mid[1]))
        for i in range(len(coords) - 1):
            u = (round(coords[i][0], 4), round(coords[i][1], 4))
            v = (round(coords[i + 1][0], 4), round(coords[i + 1][1], 4))
            if u != v:
                graph.add_edge(u, v)

    junction_nodes = [node for node, deg in graph.degree() if deg >= 3]
    area_km2 = math.pi * (radius_km ** 2)
    densities: Dict[int, float] = {}

    for idx, (lat, lon) in enumerate(seg_midpoints):
        count = sum(
            1
            for j_lat, j_lon in junction_nodes
            if haversine_km(lat, lon, j_lat, j_lon) <= radius_km
        )
        # Include endpoint proximity heuristic if graph has sparse single segments
        densities[idx] = round(count / max(area_km2, 0.1), 2)

    return densities


def filter_segments_by_bounds(
    segments: List[dict],
    state: str | None = None,
    district: str | None = None,
    city: str | None = None,
    region: str | None = None,
    road_category: str | None = None,
    risk_tier: str | None = None,
    center_lat: float | None = None,
    center_lon: float | None = None,
    radius_km: float | None = None,
) -> List[dict]:
    """Filter road segments by India State/District/City hierarchy, category, risk, and radius."""
    filtered: List[dict] = []
    for seg in segments:
        if state and state != "All" and seg.get("state") != state:
            continue
        if district and district != "All" and seg.get("district") != district:
            continue
        if city and city != "All" and seg.get("city") != city:
            continue
        if region and region != "All" and seg.get("region") != region:
            continue
        if road_category and road_category != "All" and seg.get("road_category") != road_category:
            continue
        if risk_tier and risk_tier != "All" and seg.get("risk_tier") != risk_tier:
            continue
        if center_lat is not None and center_lon is not None and radius_km is not None:
            dist = haversine_km(
                center_lat,
                center_lon,
                float(seg.get("latitude", 0.0)),
                float(seg.get("longitude", 0.0)),
            )
            if dist > radius_km:
                continue
        filtered.append(seg)
    return filtered
