"""Page 3: Geospatial Accident Hotspot Intelligence (DBSCAN + Heatmaps + GeoJSON)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card
from geospatial.visualization import build_hotspot_pydeck_map, build_plotly_geo_fallback


def render() -> None:
    st.markdown("## Accident Hotspot Map & Spatial Clustering")
    st.caption(
        "Haversine DBSCAN hotspot identification, geographic risk heatmaps, high-risk junctions, and RFC 7946 GeoJSON export."
    )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    with c_ctrl1:
        eps_km = st.slider("DBSCAN Spatial Radius (km)", 0.5, 10.0, 2.0, 0.5)
    with c_ctrl2:
        min_samples = st.slider("Minimum Incidents per Cluster", 2, 5, 2, 1)
    with c_ctrl3:
        sev_filter = st.selectbox("Filter Accident Severity", ["All", "Fatal", "Serious", "Minor"])

    segments = road_service.list_road_segments_enriched()
    hotspots_data = road_service.get_geospatial_hotspots(eps_km=eps_km, min_samples=min_samples)
    dbscan = hotspots_data["dbscan"]
    junctions = hotspots_data["high_risk_junctions"]

    points = dbscan["clustered_points"]
    if sev_filter != "All":
        points = [p for p in points if p.get("severity") == sev_filter]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("DBSCAN Hotspots", dbscan["hotspots_count"], f"Radius {eps_km} km")
    with k2:
        render_kpi_card("Incident Points", len(points), "Demo / Historical Records")
    with k3:
        render_kpi_card("High-Risk Junctions", len(junctions), "Conflict Point Screening")
    with k4:
        render_kpi_card("Unclustered Noise", dbscan.get("noise_points_count", 0), "Isolated Incidents")

    map_view = st.radio("Map Style", ["PyDeck Heatmap + DBSCAN Clusters", "Plotly OpenStreetMap"], horizontal=True)
    if map_view == "PyDeck Heatmap + DBSCAN Clusters":
        st.pydeck_chart(
            build_hotspot_pydeck_map(segments, points, dbscan["hotspots"]),
            use_container_width=True,
        )
    else:
        st.plotly_chart(
            build_plotly_geo_fallback(segments, hotspots=dbscan["hotspots"]),
            use_container_width=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### DBSCAN Accident Hotspot Clusters")
        if dbscan["hotspots"]:
            st.dataframe(pd.DataFrame(dbscan["hotspots"]), use_container_width=True, hide_index=True)
        else:
            st.info("No clusters found at current radius/threshold.")

    with col_b:
        st.markdown("### High-Risk Junctions & Conflict Points")
        if junctions:
            st.dataframe(pd.DataFrame(junctions), use_container_width=True, hide_index=True)
        else:
            st.info("No junctions exceed threshold.")

    st.download_button(
        "Download Corridor + Hotspot GeoJSON",
        data=json.dumps(hotspots_data["geojson"], indent=2),
        file_name="roadguard_hotspots.geojson",
        mime="application/geo+json",
        use_container_width=True,
    )

    render_disclaimer(
        "Dataset Provenance Notice: Accident point records labeled `synthetic_corridor_demo` are provided "
        "to demonstrate DBSCAN clustering and spatial visualization pipelines without fabricating empirical police crash logs."
    )
