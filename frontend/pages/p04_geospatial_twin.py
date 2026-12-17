"""Page 4: Geospatial Road Digital Twin."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from geospatial.geometry_features import filter_segments_by_bounds
from geospatial.visualization import build_plotly_geo_fallback, build_pydeck_road_map
from integrations.open_meteo import fetch_weather_for_location
from integrations.openstreetmap import fetch_osm_road_segments
from frontend.components.ui_components import render_disclaimer, risk_badge_html


def render() -> None:
    st.markdown("## Geospatial Road Digital Twin")
    st.caption(
        "Inspect individual road geometries, computed curvature, weather context, hazard markers, and data provenance."
    )

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()

    with st.sidebar:
        st.markdown("### Map Filters")
        regions = ["All"] + sorted({s.get("region", "Unspecified") for s in segments})
        cats = ["All"] + sorted({s.get("road_category", "Unknown") for s in segments})
        sel_region = st.selectbox("Region", regions)
        sel_cat = st.selectbox("Road Category", cats)
        sel_tier = st.selectbox("Risk Tier", ["All", "High", "Medium", "Low"])
        map_engine = st.radio("Map Renderer", ["PyDeck 3D Corridor", "Plotly OpenStreetMap"], index=0)

    filtered = filter_segments_by_bounds(
        segments, region=sel_region, road_category=sel_cat, risk_tier=sel_tier
    )

    if not filtered:
        st.warning("No road segments match the selected filters.")
        return

    seg_ids = [s["segment_id"] for s in filtered]
    selected_id = st.selectbox(
        "Select Road Segment to Inspect",
        seg_ids,
        format_func=lambda sid: next(
            (f"{s['segment_id']} — {s['name']} ({s['risk_tier']} Risk)" for s in filtered if s["segment_id"] == sid),
            sid,
        ),
    )
    selected_seg = next(s for s in filtered if s["segment_id"] == selected_id)

    if map_engine == "PyDeck 3D Corridor":
        st.pydeck_chart(
            build_pydeck_road_map(filtered, hazards=hazards, selected_segment_id=selected_id),
            use_container_width=True,
        )
    else:
        st.plotly_chart(
            build_plotly_geo_fallback(filtered, hazards=hazards),
            use_container_width=True,
        )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="rg-panel">
                <h4>Segment Inspector: {selected_seg['segment_id']} — {selected_seg['name']}</h4>
                {risk_badge_html(selected_seg['risk_tier'])}
                <p style="margin-top:0.7rem;">
                    <strong>Category:</strong> {selected_seg['road_category']} |
                    <strong>Region:</strong> {selected_seg['region']}<br/>
                    <strong>Risk Index:</strong> {selected_seg['risk_score']} / 100 |
                    <strong>Data Completeness:</strong> {selected_seg['data_completeness_pct']}%<br/>
                    <strong>Geometry Length:</strong> {selected_seg.get('length_km', 0)} km |
                    <strong>Computed Curvature:</strong> {selected_seg.get('computed_curvature_index', selected_seg['curvature_index'])}
                    (Sinuosity {selected_seg.get('sinuosity', 1.0)})<br/>
                    <strong>Surface:</strong> {selected_seg['surface_condition']} |
                    <strong>Lighting:</strong> {selected_seg['lighting_status']} |
                    <strong>Signage:</strong> {selected_seg['signage_quality']}<br/>
                    <strong>Posted Speed Limit:</strong> {selected_seg['posted_speed_kmh']} km/h |
                    <strong>Source:</strong> <code>{selected_seg['data_source']}</code><br/>
                    <strong>Timestamp:</strong> <code>{selected_seg['collected_at']}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown("#### Contributing Risk Drivers & Weather")
        st.write(
            f"**Weather:** {selected_seg.get('weather_condition')} | "
            f"Rain: {selected_seg.get('rainfall_mm_hr', 0)} mm/hr | "
            f"Visibility: {selected_seg.get('visibility_m', 'N/A')} m"
        )
        for drv in selected_seg.get("top_risk_drivers", []):
            st.write(f"- **{drv['factor']}**: +{drv['points']} pts ({drv['observed_value']})")

        if st.button("Query Live OSM & Open-Meteo Near Segment", use_container_width=True):
            osm_res = fetch_osm_road_segments(
                lat=selected_seg["latitude"],
                lon=selected_seg["longitude"],
                radius_m=2000,
                limit=8,
            )
            weather_res = fetch_weather_for_location(
                lat=selected_seg["latitude"], lon=selected_seg["longitude"]
            )
            st.info(
                f"OSM Status: `{osm_res['status']}` ({len(osm_res['segments'])} ways, source `{osm_res['source']}`) | "
                f"Weather: `{weather_res['weather_condition']}` ({weather_res['temperature_c']} C, source `{weather_res['source']}`)"
            )

    render_disclaimer(
        "Data Provenance Note: OpenStreetMap provides road geometry and community-mapped tags; it does NOT "
        "provide live traffic density or verified engineering pavement condition ratings."
    )
