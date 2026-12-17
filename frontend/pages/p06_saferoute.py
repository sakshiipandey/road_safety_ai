"""Page 6: SafeRoute AI — Risk-Aware Indian Route Recommendation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card
from intelligence.saferoute import SafeRouteEngine


def render() -> None:
    st.markdown("## SafeRoute AI — Risk-Aware Route Recommendation")
    st.caption(
        "Compare Fastest, Safest Available, and Balanced corridor routes across road condition risk, verified hazards, incidents, and weather exposure."
    )

    locations = SafeRouteEngine.available_locations()
    modes = SafeRouteEngine.available_travel_modes()

    with st.form("saferoute_v3_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            origin = st.selectbox("Starting Location", locations, index=0)
        with c2:
            destination = st.selectbox("Destination", locations, index=8)
        with c3:
            travel_mode = st.selectbox("Travel Mode", modes, index=0)

        with st.expander("Configure Custom Risk-Cost Weights"):
            w1, w2, w3, w4, w5 = st.columns(5)
            w_time = w1.slider("Travel Time", 0.0, 1.0, 0.15, 0.05)
            w_infra = w2.slider("Road Risk", 0.0, 1.0, 0.35, 0.05)
            w_weather = w3.slider("Weather", 0.0, 1.0, 0.22, 0.05)
            w_inc = w4.slider("Incidents", 0.0, 1.0, 0.14, 0.05)
            w_haz = w5.slider("Hazards", 0.0, 1.0, 0.14, 0.05)

        submitted = st.form_submit_button("Recommend SafeRoute Alternatives", use_container_width=True)

    if submitted:
        if origin == destination:
            st.error("Starting location and destination must be different.")
            return

        res = road_service.recommend_safe_routes(
            origin=origin,
            destination=destination,
            travel_mode=travel_mode,
            risk_weights={"time": w_time, "infra": w_infra, "weather": w_weather, "incident": w_inc, "hazard": w_haz},
        )
        routes = res["routes"]

        cols = st.columns(3)
        for col, r_name in zip(cols, ["Fastest Route", "Safest Available Route", "Balanced Route"]):
            rt = routes[r_name]
            with col:
                render_kpi_card(r_name, f"Safety {rt['overall_safety_score']}/100", f"{rt['distance_km']} km • ~{rt['estimated_time_min']} min")

        fig = go.Figure()
        colors = {"Fastest Route": "#F59E0B", "Safest Available Route": "#10B981", "Balanced Route": "#00D4FF"}
        for r_name, rt in routes.items():
            fig.add_trace(
                go.Scattermap(
                    lat=[p[0] for p in rt["coordinates"]],
                    lon=[p[1] for p in rt["coordinates"]],
                    mode="lines+markers",
                    line={"width": 5, "color": colors[r_name]},
                    marker={"size": 9, "color": colors[r_name]},
                    name=f"{r_name} (Safety {rt['overall_safety_score']})",
                )
            )
        center = routes["Safest Available Route"]["coordinates"][0]
        fig.update_layout(
            map={"style": "open-street-map", "center": {"lat": center[0], "lon": center[1]}, "zoom": 6.8},
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

        rows = [
            {
                "Route Type": r_name,
                "Corridor Path": " -> ".join(rt["path"]),
                "Distance (km)": rt["distance_km"],
                "Est. Time (min)": rt["estimated_time_min"],
                "Road Risk": rt["infrastructure_risk"],
                "Weather Exp.": rt["weather_exposure"],
                "Incident Exp.": rt["historical_incident_exposure"],
                "Hazard Exp.": rt["road_hazard_exposure"],
                "Safety Score": rt["overall_safety_score"],
            }
            for r_name, rt in routes.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        for r_name, rt in routes.items():
            st.write(f"- **{r_name}:** {rt['explanation']}")
        render_disclaimer(res["disclaimer"])
    else:
        render_disclaimer(
            "SafeRoute AI Disclaimer: Comparative safety scores help avoid high-risk curves and monsoon hazards. No route is guaranteed accident-free."
        )
