"""Page 6: Intelligent Contextual Speed Safety Advisory."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card


def render() -> None:
    st.markdown("## Intelligent Contextual Speed Safety Advisory")
    st.caption(
        "Compute context-aware cautionary speed margins based on posted speed, curvature, surface condition, and weather."
    )

    with st.form("speed_advisory_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            posted_speed = st.slider("Posted Legal Speed Limit (km/h)", 20, 120, 80, 5)
            road_category = st.selectbox(
                "Road Category",
                ["National Highway", "State Highway", "Major District Road", "Village Road"],
                index=1,
            )
            surface = st.selectbox("Surface Condition", ["Good", "Fair", "Poor", "Damaged"], index=2)
        with c2:
            weather = st.selectbox(
                "Weather Condition", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3
            )
            rainfall = st.number_input("Rainfall (mm/hr)", 0.0, 100.0, 16.0, 0.5)
            visibility = st.number_input("Visibility (m)", 50.0, 10000.0, 350.0, 50.0)
        with c3:
            curvature = st.slider("Road Curvature Index", 0.0, 1.0, 0.68, 0.02)
            traffic = st.selectbox("Traffic Observation", ["Low", "Moderate", "High"], index=1)

        submitted = st.form_submit_button("Generate Speed Safety Advisory", use_container_width=True)

    if submitted:
        res = road_service.run_speed_advisory(
            {
                "posted_speed_kmh": posted_speed,
                "road_category": road_category,
                "surface_condition": surface,
                "weather_condition": weather,
                "rainfall_mm_hr": rainfall,
                "visibility_m": visibility,
                "curvature_index": curvature,
                "traffic_density_level": traffic,
            }
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Posted Speed Limit", f"{res['posted_speed_kmh']} km/h", "Legal Reference")
        with k2:
            render_kpi_card(
                "Cautionary Advisory",
                f"{res['suggested_cautionary_max_kmh']} km/h",
                f"-{res['suggested_reduction_kmh']} km/h safety margin",
            )
        with k3:
            render_kpi_card("Advisory Level", res["advisory_level"], "Contextual Guidance")

        st.warning(f"**{res['headline_warning']}**")
        if res["adverse_condition_alerts"]:
            st.markdown("#### Adverse Condition Alerts")
            for alert in res["adverse_condition_alerts"]:
                st.write(f"- {alert}")

        st.markdown("#### Contributing Factor Breakdown")
        for f in res["contributing_factors"]:
            st.write(f"- **{f['factor']}**: {f['detail']}")

        render_disclaimer(res["compliance_note"])
    else:
        render_disclaimer(
            "Non-Binding Guidance: ROADGUARD AI v1.0 does not issue legally enforceable speed limits "
            "and does not measure live vehicle speed without a connected sensor."
        )
