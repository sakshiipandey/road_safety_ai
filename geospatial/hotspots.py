"""
ROADGUARD AI 2.0 — Geospatial Accident Hotspot Intelligence & GeoJSON Engine.

Implements:
- Haversine DBSCAN spatial clustering (`sklearn.cluster.DBSCAN`)
- High-risk junction & corridor hotspot identification
- Standard RFC 7946 GeoJSON FeatureCollection export
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import DBSCAN

from geospatial.geometry_features import haversine_km

EARTH_RADIUS_KM = 6371.0088


def detect_accident_hotspots_dbscan(
    accident_records: List[Dict[str, Any]],
    eps_km: float = 1.5,
    min_samples: int = 2,
) -> Dict[str, Any]:
    """
    Identify spatial accident hotspots using Haversine DBSCAN clustering.
    Returns cluster summaries, centroids, severity breakdown, and noise points.
    """
    valid_pts = [
        r
        for r in accident_records
        if r.get("latitude") is not None and r.get("longitude") is not None
    ]
    if not valid_pts:
        return {
            "total_records": 0,
            "hotspots_count": 0,
            "hotspots": [],
            "clustered_points": [],
        }

    coords_rad = np.radians(
        [[float(r["latitude"]), float(r["longitude"])] for r in valid_pts]
    )
    eps_rad = eps_km / EARTH_RADIUS_KM
    labels = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine").fit_predict(
        coords_rad
    )

    clusters: Dict[int, List[Dict[str, Any]]] = {}
    annotated_points: List[Dict[str, Any]] = []

    for rec, lbl in zip(valid_pts, labels):
        lbl_int = int(lbl)
        pt_copy = dict(rec)
        pt_copy["cluster_id"] = lbl_int
        annotated_points.append(pt_copy)
        if lbl_int >= 0:
            clusters.setdefault(lbl_int, []).append(pt_copy)

    hotspots: List[Dict[str, Any]] = []
    for cid, members in clusters.items():
        lat_mean = float(np.mean([float(m["latitude"]) for m in members]))
        lon_mean = float(np.mean([float(m["longitude"]) for m in members]))
        fatal_cnt = sum(1 for m in members if m.get("severity") == "Fatal")
        serious_cnt = sum(1 for m in members if m.get("severity") == "Serious")
        minor_cnt = sum(1 for m in members if m.get("severity") == "Minor")
        speed_cnt = sum(1 for m in members if int(m.get("speed_related") or 0) == 1)

        # Weighted severity-adjusted hotspot intensity score
        intensity = round(fatal_cnt * 3.0 + serious_cnt * 1.8 + minor_cnt * 1.0, 2)
        seg_ids = sorted({str(m["segment_id"]) for m in members if m.get("segment_id")})

        hotspots.append(
            {
                "hotspot_id": f"HS-{cid + 1:02d}",
                "cluster_id": cid,
                "centroid_lat": round(lat_mean, 5),
                "centroid_lon": round(lon_mean, 5),
                "incident_count": len(members),
                "fatal_count": fatal_cnt,
                "serious_count": serious_cnt,
                "minor_count": minor_cnt,
                "speed_related_pct": round((speed_cnt / len(members)) * 100.0, 1),
                "intensity_score": intensity,
                "severity_tier": (
                    "Critical" if fatal_cnt >= 1 or intensity >= 7.0 else "Elevated"
                ),
                "linked_segments": seg_ids,
                "provenance": members[0].get("source_provenance", "mixed"),
            }
        )

    hotspots.sort(key=lambda h: h["intensity_score"], reverse=True)
    return {
        "total_records": len(valid_pts),
        "eps_km": eps_km,
        "min_samples": min_samples,
        "hotspots_count": len(hotspots),
        "noise_points_count": int(sum(1 for l in labels if l == -1)),
        "hotspots": hotspots,
        "clustered_points": annotated_points,
    }


def identify_high_risk_junctions(
    segments: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """
    Identify high-risk junction & curve conflict points where intersection density,
    curvature, speed, and nearby hazards converge.
    """
    hazards = hazards or []
    junctions: List[Dict[str, Any]] = []

    for seg in segments:
        inter_density = float(seg.get("intersection_density") or 0.0)
        curv = float(seg.get("curvature_index") or 0.0)
        speed = int(seg.get("posted_speed_kmh") or 60)
        risk_score = float(seg.get("risk_score") or 0.0)

        nearby_haz = sum(
            1
            for h in hazards
            if h.get("latitude") is not None
            and haversine_km(
                float(seg["latitude"]),
                float(seg["longitude"]),
                float(h["latitude"]),
                float(h["longitude"]),
            )
            <= 2.0
        )
        junction_risk = round(
            min(
                100.0,
                inter_density * 11.0
                + curv * 24.0
                + max(0, speed - 45) * 0.45
                + nearby_haz * 6.0
                + risk_score * 0.25,
            ),
            1,
        )
        if inter_density >= 2.0 or junction_risk >= 52.0:
            junctions.append(
                {
                    "segment_id": seg["segment_id"],
                    "name": seg["name"],
                    "latitude": seg["latitude"],
                    "longitude": seg["longitude"],
                    "intersection_density": inter_density,
                    "curvature_index": curv,
                    "posted_speed_kmh": speed,
                    "nearby_hazards": nearby_haz,
                    "junction_risk_index": junction_risk,
                    "tier": "Critical" if junction_risk >= 70.0 else "High",
                }
            )

    junctions.sort(key=lambda j: j["junction_risk_index"], reverse=True)
    return junctions


def export_corridor_geojson(
    segments: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]] | None = None,
    hotspots: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Export segments (LineString), hazards (Point), and DBSCAN hotspots (Point) as GeoJSON."""
    features: List[Dict[str, Any]] = []

    for seg in segments:
        geom = seg.get("geometry", [])
        if len(geom) >= 2:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[float(pt[1]), float(pt[0])] for pt in geom],
                    },
                    "properties": {
                        "feature_kind": "road_segment",
                        "segment_id": seg.get("segment_id"),
                        "name": seg.get("name"),
                        "road_category": seg.get("road_category"),
                        "risk_tier": seg.get("risk_tier"),
                        "risk_score": seg.get("risk_score"),
                        "data_source": seg.get("data_source"),
                    },
                }
            )

    for haz in hazards or []:
        if haz.get("latitude") is not None and haz.get("longitude") is not None:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [float(haz["longitude"]), float(haz["latitude"])],
                    },
                    "properties": {
                        "feature_kind": "hazard_report",
                        "id": haz.get("id"),
                        "hazard_type": haz.get("hazard_type"),
                        "severity": haz.get("severity_hint"),
                        "verification_status": haz.get("verification_status"),
                    },
                }
            )

    for hs in hotspots or []:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(hs["centroid_lon"]), float(hs["centroid_lat"])],
                },
                "properties": {
                    "feature_kind": "dbscan_hotspot",
                    "hotspot_id": hs["hotspot_id"],
                    "incident_count": hs["incident_count"],
                    "intensity_score": hs["intensity_score"],
                    "severity_tier": hs["severity_tier"],
                },
            }
        )

    return {"type": "FeatureCollection", "features": features}


def cluster_complaints_dbscan(
    complaints: List[Dict[str, Any]],
    eps_km: float = 2.0,
    min_samples: int = 2,
) -> Dict[str, Any]:
    """Cluster geo-consented citizen complaints using Haversine DBSCAN."""
    geo_pts = [
        c
        for c in complaints
        if c.get("latitude") is not None and c.get("longitude") is not None
    ]
    if not geo_pts:
        return {"total_geo_complaints": 0, "clusters_count": 0, "clusters": []}

    coords_rad = np.radians([[float(c["latitude"]), float(c["longitude"])] for c in geo_pts])
    labels = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=min_samples,
        metric="haversine",
    ).fit_predict(coords_rad)

    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for c, lbl in zip(geo_pts, labels):
        if int(lbl) >= 0:
            grouped.setdefault(int(lbl), []).append(c)

    clusters = []
    for cid, items in grouped.items():
        categories = sorted({str(i["category"]) for i in items})
        clusters.append(
            {
                "cluster_id": f"CMP-CL-{cid + 1:02d}",
                "centroid_lat": round(float(np.mean([float(i["latitude"]) for i in items])), 5),
                "centroid_lon": round(float(np.mean([float(i["longitude"]) for i in items])), 5),
                "complaint_count": len(items),
                "categories": categories,
                "states": sorted({str(i.get("state", "")) for i in items}),
            }
        )
    clusters.sort(key=lambda x: x["complaint_count"], reverse=True)
    return {
        "total_geo_complaints": len(geo_pts),
        "clusters_count": len(clusters),
        "clusters": clusters,
    }
