"""Page 2: Indian Road Safety Map (State/District/City + DBSCAN Hotspots + GeoJSON)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card, risk_badge_html
from geospatial.geometry_features import filter_segments_by_bounds
from geospatial.visualization import (
    build_hotspot_pydeck_map,
    build_plotly_geo_fallback,
    build_pydeck_road_map,
)


def render() -> None:
    st.markdown("## Indian Road Safety & Hotspot Map")
    st.caption(
        "Filter Indian corridors by State, District, City, and Risk Tier. Inspect DBSCAN accident hotspots, complaint clusters, and missing OSM attributes."
    )

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()
    hotspots_data = road_service.get_geospatial_hotspots(eps_km=2.0, min_samples=2)

    f1, f2, f3, f4 = st.columns(4)
    states = ["All"] + sorted({s.get("state", "Karnataka") for s in segments})
    sel_state = f1.selectbox("State", states)

    state_segs = [s for s in segments if sel_state == "All" or s.get("state") == sel_state]
    districts = ["All"] + sorted({s.get("district", "Unspecified") for s in state_segs})
    sel_district = f2.selectbox("District", districts)

    dist_segs = [s for s in state_segs if sel_district == "All" or s.get("district") == sel_district]
    cities = ["All"] + sorted({s.get("city", "Rural Corridor") for s in dist_segs})
    sel_city = f3.selectbox("City / Town", cities)
    sel_tier = f4.selectbox("Risk Tier", ["All", "High", "Medium", "Low"])

    filtered = filter_segments_by_bounds(
        segments, state=sel_state, district=sel_district, city=sel_city, risk_tier=sel_tier
    )
    if not filtered:
        st.warning("No road segments match the selected Indian administrative filters.")
        return

    dbscan = hotspots_data["dbscan"]
    cmp_clusters = hotspots_data.get("complaint_clusters", {})
    junctions = hotspots_data["high_risk_junctions"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Segments", len(filtered), f"State: {sel_state}")
    with k2:
        render_kpi_card("DBSCAN Hotspots", dbscan["hotspots_count"], "Accident Spatial Clusters")
    with k3:
        render_kpi_card("Complaint Clusters", cmp_clusters.get("clusters_count", 0), "Geo-Consented Reports")
    with k4:
        render_kpi_card("High-Risk Junctions", len(junctions), "Conflict Point Screening")

    map_layer = st.radio(
        "Map Layer Mode",
        ["Corridor Digital Twin (PyDeck)", "DBSCAN Accident Heatmap (PyDeck)", "OpenStreetMap (Plotly)"],
        horizontal=True,
    )

    selected_id = st.selectbox(
        "Inspect Road Segment",
        [s["segment_id"] for s in filtered],
        format_func=lambda sid: next(
            (f"{s['segment_id']} — {s['name']} [{s.get('district')}, {s.get('state')}] ({s['risk_tier']})" for s in filtered if s["segment_id"] == sid),
            sid,
        ),
    )
    seg = next(s for s in filtered if s["segment_id"] == selected_id)

    if map_layer == "Corridor Digital Twin (PyDeck)":
        st.pydeck_chart(
            build_pydeck_road_map(filtered, hazards=hazards, selected_segment_id=selected_id),
            use_container_width=True,
        )
    elif map_layer == "DBSCAN Accident Heatmap (PyDeck)":
        st.pydeck_chart(
            build_hotspot_pydeck_map(filtered, dbscan["clustered_points"], dbscan["hotspots"]),
            use_container_width=True,
        )
    else:
        st.plotly_chart(
            build_plotly_geo_fallback(filtered, hazards=hazards, hotspots=dbscan["hotspots"]),
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="rg-panel">
                <h4>{seg['segment_id']} — {seg['name']}</h4>
                {risk_badge_html(seg['risk_tier'])}
                <p style="margin-top:0.6rem;">
                    <strong>Location:</strong> {seg.get('city')}, {seg.get('district')}, {seg.get('state')}<br/>
                    <strong>Category:</strong> {seg['road_category']} | <strong>Risk Index:</strong> {seg['risk_score']}/100<br/>
                    <strong>Curvature:</strong> {seg.get('computed_curvature_index', seg['curvature_index'])} |
                    <strong>Surface:</strong> {seg['surface_condition']} | <strong>Lighting:</strong> {seg['lighting_status']}<br/>
                    <strong>Data Completeness:</strong> {seg['data_completeness_pct']}% | <strong>Source:</strong> <code>{seg['data_source']}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown("#### DBSCAN Hotspots & Complaint Clusters")
        if dbscan["hotspots"]:
            st.dataframe(pd.DataFrame(dbscan["hotspots"]), use_container_width=True, hide_index=True)
        if cmp_clusters.get("clusters"):
            st.caption("Location-Based Citizen Complaint Clusters")
            st.dataframe(pd.DataFrame(cmp_clusters["clusters"]), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Indian Corridor + Hotspot GeoJSON",
        data=json.dumps(hotspots_data["geojson"], indent=2),
        file_name="roadguard_india_hotspots.geojson",
        mime="application/geo+json",
        use_container_width=True,
    )

    render_disclaimer(
        "Geographical Transparency: OpenStreetMap does not guarantee complete `maxspeed`, `surface`, or `lit` tags on Indian rural roads; "
        "missing attributes are tracked explicitly in Data Completeness %. Seeded accident points are labelled demo records."
    )
