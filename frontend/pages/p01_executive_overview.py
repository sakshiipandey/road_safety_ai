"""Page 1: Executive Overview — Smart Government Command Center."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from config import settings
from frontend.components.ui_components import (
    plot_data_completeness,
    plot_hazard_categories,
    plot_risk_distribution,
    render_disclaimer,
    render_kpi_card,
)


def render(navigate_to) -> None:
    st.markdown(
        f"""
        <div class="rg-hero">
            <span class="rg-badge">{settings.COMPETITION} • ROADGUARD AI {settings.APP_VERSION}</span>
            <h1>{settings.APP_NAME} — Smart Safety Command Center</h1>
            <p><strong>{settings.APP_FULL_NAME}</strong><br/>
            Theme: <em>{settings.THEME}</em> • {settings.TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()
    tasks = road_service.list_inspection_tasks()
    ranked = road_service.get_prioritized_actions()

    high_risk = sum(1 for s in segments if s.get("risk_tier") == "High")
    verified_haz = sum(1 for h in hazards if h.get("verification_status") == "verified")
    pending_insp = sum(1 for t in tasks if t.get("status") in ("open", "in_progress"))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Monitored Segments", len(segments), "Rural & Highway Corridors")
    with k2:
        render_kpi_card("High-Risk Corridors", high_risk, "Flagged by Multi-Factor Engine")
    with k3:
        render_kpi_card("Verified Hazards", verified_haz, f"{len(hazards)} Total Reports Logged")
    with k4:
        render_kpi_card("Pending Inspections", pending_insp, f"{len(tasks)} Active Authority Tasks")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_risk_distribution(segments), use_container_width=True)
    with c2:
        st.plotly_chart(plot_hazard_categories(hazards), use_container_width=True)

    st.plotly_chart(plot_data_completeness(segments), use_container_width=True)

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.markdown("### Top Priority Inspection Queue")
        if ranked:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Rank": r["rank"],
                            "Segment": r["segment_id"],
                            "Corridor": r["name"],
                            "Priority": r["priority_category"],
                            "Score": r["priority_score"],
                            "Est. Cost": r["estimated_intervention_cost"],
                        }
                        for r in ranked[:6]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
    with col_right:
        st.markdown("### Command Center Quick Launch")
        if st.button("Open SafeRoute AI Navigation", use_container_width=True):
            navigate_to("SafeRoute AI")
        if st.button("Inspect Accident Hotspot Map (DBSCAN)", use_container_width=True):
            navigate_to("Accident Hotspot Map")
        if st.button("Ask AI Safety Copilot (RAG)", use_container_width=True):
            navigate_to("AI Safety Copilot")
        if st.button("Run Smart Intervention Simulator", use_container_width=True):
            navigate_to("Intervention Simulator")
        if st.button("Open Authority Action Center", use_container_width=True):
            navigate_to("Authority Action Center")

    render_disclaimer(
        "Demo & Scientific Integrity Notice: Corridor baseline records and seeded accident logs are clearly "
        "labelled demonstration datasets. ROADGUARD AI 2.0 is a preventive engineering decision-support platform, "
        "not a certified crash probability oracle or automated traffic enforcement system."
    )
