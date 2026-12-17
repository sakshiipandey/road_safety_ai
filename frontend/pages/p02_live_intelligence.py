"""Page 2: Live Road Intelligence & Weather-Aware Risk Engine."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card, risk_badge_html
from geospatial.geometry_features import filter_segments_by_bounds
from geospatial.visualization import build_plotly_geo_fallback, build_pydeck_road_map
from integrations.openstreetmap import fetch_osm_road_segments


def render() -> None:
    st.markdown("## Live Road Intelligence & Weather-Aware Digital Twin")
    st.caption(
        "Inspect road geometry, curvature, current weather observations vs 24-hour forecast exposure, and OSM provenance."
    )

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()

    with st.sidebar:
        st.markdown("### Corridor Filters")
        regions = ["All"] + sorted({s.get("region", "Unspecified") for s in segments})
        cats = ["All"] + sorted({s.get("road_category", "Unknown") for s in segments})
        sel_region = st.selectbox("Region", regions)
        sel_cat = st.selectbox("Road Category", cats)
        sel_tier = st.selectbox("Risk Tier", ["All", "High", "Medium", "Low"])
        map_mode = st.radio("Map Renderer", ["PyDeck 3D Corridor", "Plotly OpenStreetMap"], index=0)

    filtered = filter_segments_by_bounds(
        segments, region=sel_region, road_category=sel_cat, risk_tier=sel_tier
    )
    if not filtered:
        st.warning("No segments match selected filters.")
        return

    selected_id = st.selectbox(
        "Inspect Road Segment",
        [s["segment_id"] for s in filtered],
        format_func=lambda sid: next(
            (f"{s['segment_id']} — {s['name']} ({s['risk_tier']} | {s['risk_score']}/100)" for s in filtered if s["segment_id"] == sid),
            sid,
        ),
    )
    seg = next(s for s in filtered if s["segment_id"] == selected_id)

    if map_mode == "PyDeck 3D Corridor":
        st.pydeck_chart(
            build_pydeck_road_map(filtered, hazards=hazards, selected_segment_id=selected_id),
            use_container_width=True,
        )
    else:
        st.plotly_chart(build_plotly_geo_fallback(filtered, hazards=hazards), use_container_width=True)

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="rg-panel">
                <h4>{seg['segment_id']} — {seg['name']}</h4>
                {risk_badge_html(seg['risk_tier'])}
                <p style="margin-top:0.65rem;">
                    <strong>Category:</strong> {seg['road_category']} | <strong>Region:</strong> {seg['region']}<br/>
                    <strong>Risk Index:</strong> {seg['risk_score']}/100 | <strong>Completeness:</strong> {seg['data_completeness_pct']}%<br/>
                    <strong>Length:</strong> {seg.get('length_km', 0)} km | <strong>Curvature:</strong> {seg.get('computed_curvature_index', seg['curvature_index'])} (Sinuosity {seg.get('sinuosity', 1.0)})<br/>
                    <strong>Surface:</strong> {seg['surface_condition']} | <strong>Drainage:</strong> {seg.get('drainage_quality', 'Fair')} | <strong>Barriers:</strong> {seg.get('safety_barrier_status', 'Partial')}<br/>
                    <strong>Lighting:</strong> {seg['lighting_status']} | <strong>Signage:</strong> {seg['signage_quality']} | <strong>Limit:</strong> {seg['posted_speed_kmh']} km/h<br/>
                    <strong>Provenance:</strong> <code>{seg['data_source']}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        wr_bundle = road_service.run_weather_risk_assessment(selected_id)
        weather = wr_bundle["weather"]
        wr = wr_bundle["weather_risk"]

        st.markdown("#### Weather-Aware Risk Intelligence")
        w1, w2 = st.columns(2)
        with w1:
            render_kpi_card(
                "Weather Risk Index",
                f"{wr['compound_weather_risk_score']}/100",
                f"Tier: {wr['weather_risk_tier']} ({weather['observation_type']})",
            )
        with w2:
            render_kpi_card(
                "Current Condition",
                weather["weather_condition"],
                f"Rain {weather['rainfall_mm_hr']} mm/h | Vis {int(weather.get('visibility_m') or 5000)} m",
            )

        for adv in wr["advisories"]:
            st.info(adv)

        if wr.get("forecast_24h_peak_risk"):
            pk = wr["forecast_24h_peak_risk"]
            st.caption(
                f"24h Forecast Peak Window (`FORECAST` — NOT live sensor): {pk['time']} | "
                f"{pk['condition']} ({pk['precipitation_mm_hr']} mm/hr, vis {pk['visibility_m']} m)"
            )

    if weather.get("forecast_24h"):
        df_fc = pd.DataFrame(weather["forecast_24h"])
        fig_fc = px.line(
            df_fc,
            x="time",
            y="precipitation_mm_hr",
            title="Open-Meteo 24-Hour Precipitation Forecast (Clearly Labelled Forecast)",
            markers=True,
        )
        fig_fc.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=280)
        st.plotly_chart(fig_fc, use_container_width=True)

    if st.button("Query Live OSM Ways Near Selected Corridor", use_container_width=True):
        osm_res = fetch_osm_road_segments(lat=seg["latitude"], lon=seg["longitude"], radius_m=2000, limit=8)
        st.success(f"OSM status `{osm_res['status']}` — fetched {len(osm_res['segments'])} ways (cached={osm_res['from_cache']}).")

    with st.expander("Contextual Speed Safety Advisory for Selected Corridor"):
        adv = road_service.run_speed_advisory(
            {
                "posted_speed_kmh": int(seg["posted_speed_kmh"]),
                "road_category": seg["road_category"],
                "surface_condition": seg["surface_condition"],
                "weather_condition": weather["weather_condition"],
                "rainfall_mm_hr": float(weather["rainfall_mm_hr"]),
                "visibility_m": weather.get("visibility_m"),
                "curvature_index": float(seg["curvature_index"]),
                "traffic_density_level": seg.get("traffic_density_level", "Moderate"),
            }
        )
        a1, a2, a3 = st.columns(3)
        a1.metric("Posted Legal Limit", f"{adv['posted_speed_kmh']} km/h")
        a2.metric("Suggested Cautionary Max", f"{adv['suggested_cautionary_max_kmh']} km/h", f"-{adv['suggested_reduction_kmh']} km/h")
        a3.metric("Advisory Level", adv["advisory_level"])
        st.warning(adv["headline_warning"])
        st.caption(adv["compliance_note"])

    render_disclaimer(
        "Data Transparency: OpenStreetMap does not provide live traffic density or verified engineering pavement condition. "
        "Current weather observations and 24-hour forecast series from Open-Meteo are strictly separated."
    )
