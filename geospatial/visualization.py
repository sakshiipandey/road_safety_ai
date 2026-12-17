"""
ROADGUARD AI 2.0 — Interactive Map Visualization Builders (PyDeck Heatmaps & Plotly).
"""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
import pydeck as pdk

RISK_RGB = {
    "High": [239, 68, 68, 220],
    "Medium": [245, 158, 11, 215],
    "Low": [16, 185, 129, 215],
}

RISK_HEX = {
    "High": "#EF4444",
    "Medium": "#F59E0B",
    "Low": "#10B981",
}


def build_pydeck_road_map(
    segments: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]] | None = None,
    selected_segment_id: str | None = None,
) -> pdk.Deck:
    """Create an interactive PyDeck geospatial digital-twin map of road segments & hazards."""
    hazards = hazards or []
    path_rows: List[Dict[str, Any]] = []
    for seg in segments:
        geom = seg.get("geometry", [])
        if len(geom) < 2:
            continue
        lonlat_path = [[float(pt[1]), float(pt[0])] for pt in geom]
        tier = seg.get("risk_tier", "Medium")
        is_sel = seg.get("segment_id") == selected_segment_id
        color = [0, 212, 255, 255] if is_sel else RISK_RGB.get(tier, [59, 130, 246, 210])
        path_rows.append(
            {
                "segment_id": seg.get("segment_id"),
                "name": seg.get("name"),
                "road_category": seg.get("road_category"),
                "risk_tier": tier,
                "risk_score": seg.get("risk_score", 0),
                "surface": seg.get("surface_condition", "Unknown"),
                "speed": seg.get("posted_speed_kmh", 60),
                "path": lonlat_path,
                "color": color,
                "width": 11 if is_sel else 6,
            }
        )

    hazard_rows = [
        {
            "id": h.get("id"),
            "name": f"Hazard: {h.get('hazard_type')}",
            "segment_id": h.get("segment_id") or "Geo Pin",
            "risk_tier": h.get("severity_hint", "Medium"),
            "risk_score": h.get("verification_status", "pending"),
            "surface": h.get("description", ""),
            "speed": "-",
            "position": [float(h["longitude"]), float(h["latitude"])],
            "color": [255, 90, 31, 230] if h.get("severity_hint") == "High" else [56, 189, 248, 220],
        }
        for h in hazards
        if h.get("latitude") is not None and h.get("longitude") is not None
    ]

    if segments:
        focus_seg = next(
            (s for s in segments if s.get("segment_id") == selected_segment_id),
            segments[0],
        )
        center_lat = float(focus_seg.get("latitude", 12.97))
        center_lon = float(focus_seg.get("longitude", 77.59))
    else:
        center_lat, center_lon = 12.97, 77.59

    layers = [
        pdk.Layer(
            "PathLayer",
            data=path_rows,
            get_path="path",
            get_color="color",
            get_width="width",
            width_min_pixels=4,
            pickable=True,
            auto_highlight=True,
        )
    ]
    if hazard_rows:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=hazard_rows,
                get_position="position",
                get_fill_color="color",
                get_radius=240,
                radius_min_pixels=6,
                radius_max_pixels=14,
                pickable=True,
            )
        )

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=10 if selected_segment_id else 7.5,
        pitch=30,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": "<b>{name}</b><br/>Segment: {segment_id}<br/>Risk/Status: {risk_tier} ({risk_score})<br/>Detail: {surface} | Limit: {speed} km/h",
            "style": {"backgroundColor": "#0B1528", "color": "#F8FAFC", "fontSize": "12px"},
        },
    )


def build_hotspot_pydeck_map(
    segments: List[Dict[str, Any]],
    accident_points: List[Dict[str, Any]],
    hotspots: List[Dict[str, Any]],
) -> pdk.Deck:
    """Create a PyDeck map with risk heatmap, DBSCAN hotspot centroids, and road corridors."""
    path_rows = [
        {
            "name": s.get("name"),
            "segment_id": s.get("segment_id"),
            "path": [[float(pt[1]), float(pt[0])] for pt in s.get("geometry", [])],
            "color": RISK_RGB.get(s.get("risk_tier", "Medium"), [59, 130, 246, 180]),
        }
        for s in segments
        if len(s.get("geometry", [])) >= 2
    ]

    weight_map = {"Fatal": 3.0, "Serious": 2.0, "Minor": 1.0}
    heat_rows = [
        {
            "position": [float(p["longitude"]), float(p["latitude"])],
            "weight": weight_map.get(p.get("severity", "Minor"), 1.0),
            "name": f"Incident ({p.get('severity')})",
            "detail": f"Weather: {p.get('weather_condition')} | {p.get('lighting_condition')}",
        }
        for p in accident_points
        if p.get("latitude") is not None and p.get("longitude") is not None
    ]

    cluster_rows = [
        {
            "position": [float(h["centroid_lon"]), float(h["centroid_lat"])],
            "radius": 900 + h["incident_count"] * 350,
            "name": f"DBSCAN Hotspot {h['hotspot_id']} ({h['severity_tier']})",
            "detail": f"Incidents: {h['incident_count']} (Fatal: {h['fatal_count']}, Serious: {h['serious_count']}) | Intensity: {h['intensity_score']}",
        }
        for h in hotspots
    ]

    layers = [
        pdk.Layer(
            "PathLayer",
            data=path_rows,
            get_path="path",
            get_color="color",
            get_width=5,
            width_min_pixels=3,
        )
    ]
    if heat_rows:
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                data=heat_rows,
                get_position="position",
                get_weight="weight",
                radiusPixels=45,
                intensity=1.2,
                threshold=0.1,
            )
        )
    if cluster_rows:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=cluster_rows,
                get_position="position",
                get_fill_color=[0, 212, 255, 110],
                get_line_color=[0, 212, 255, 255],
                stroked=True,
                line_width_min_pixels=2,
                get_radius="radius",
                pickable=True,
            )
        )

    center_lat = float(segments[0]["latitude"]) if segments else 12.97
    center_lon = float(segments[0]["longitude"]) if segments else 77.59

    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=7.5, pitch=25),
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": "<b>{name}</b><br/>{detail}",
            "style": {"backgroundColor": "#0B1528", "color": "#F8FAFC", "fontSize": "12px"},
        },
    )


def build_plotly_geo_fallback(
    segments: List[Dict[str, Any]],
    hazards: List[Dict[str, Any]] | None = None,
    hotspots: List[Dict[str, Any]] | None = None,
) -> go.Figure:
    """Offline-friendly Plotly scattermap visualization of corridors, hazards, and hotspots."""
    hazards = hazards or []
    hotspots = hotspots or []
    fig = go.Figure()

    for seg in segments:
        geom = seg.get("geometry", [])
        if not geom:
            continue
        lats = [p[0] for p in geom]
        lons = [p[1] for p in geom]
        tier = seg.get("risk_tier", "Medium")
        fig.add_trace(
            go.Scattermap(
                lat=lats,
                lon=lons,
                mode="lines+markers",
                line={"width": 4, "color": RISK_HEX.get(tier, "#3B82F6")},
                marker={"size": 7, "color": RISK_HEX.get(tier, "#3B82F6")},
                name=f"{seg.get('segment_id')} ({tier})",
                text=(
                    f"{seg.get('name')}<br>Risk: {tier} ({seg.get('risk_score')}/100)"
                    f"<br>Category: {seg.get('road_category')}"
                ),
                hoverinfo="text",
            )
        )

    if hazards:
        fig.add_trace(
            go.Scattermap(
                lat=[h["latitude"] for h in hazards],
                lon=[h["longitude"] for h in hazards],
                mode="markers",
                marker={"size": 11, "color": "#00D4FF"},
                name="Reported Hazards",
                text=[
                    f"Hazard: {h.get('hazard_type')} ({h.get('verification_status')})"
                    for h in hazards
                ],
                hoverinfo="text",
            )
        )

    if hotspots:
        fig.add_trace(
            go.Scattermap(
                lat=[h["centroid_lat"] for h in hotspots],
                lon=[h["centroid_lon"] for h in hotspots],
                mode="markers",
                marker={"size": 18, "color": "#FF4B4B", "opacity": 0.75},
                name="DBSCAN Hotspots",
                text=[
                    f"Hotspot {h['hotspot_id']}: {h['incident_count']} incidents (Intensity {h['intensity_score']})"
                    for h in hotspots
                ],
                hoverinfo="text",
            )
        )

    center_lat = float(segments[0].get("latitude", 12.97)) if segments else 12.97
    center_lon = float(segments[0].get("longitude", 77.59)) if segments else 77.59

    fig.update_layout(
        map={
            "style": "open-street-map",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 7.5,
        },
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="#0B1528",
        font={"color": "#E2E8F0"},
        height=440,
        showlegend=True,
        legend={"bgcolor": "rgba(11,21,40,0.85)"},
    )
    return fig
