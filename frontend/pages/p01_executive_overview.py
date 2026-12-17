"""Page 1: Executive Dashboard — ROADGUARD AI 3.0."""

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
from intelligence.multilingual import get_ui_text


def render(navigate_to) -> None:
    ui_lang = st.session_state.get("ui_lang", "en-IN")
    strings = get_ui_text(ui_lang)

    st.markdown(
        f"""
        <div class="rg-hero">
            <span class="rg-badge">{settings.COMPETITION} • ROADGUARD AI {settings.APP_VERSION} • SARVAM AI ENABLED</span>
            <h1>{strings['hero_title']}</h1>
            <p><strong>{strings['hero_sub']}</strong><br/>
            Theme: <em>{settings.THEME}</em></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()
    complaints = road_service.list_complaints()
    tasks = road_service.list_inspection_tasks()
    ranked = road_service.get_prioritized_actions()

    high_risk = sum(1 for s in segments if s.get("risk_tier") == "High")
    states_cnt = len({s.get("state", "Karnataka") for s in segments})
    verified_cmp = sum(1 for c in complaints if c.get("status") in ("Verified", "Assigned", "In Progress"))
    pending_insp = sum(1 for t in tasks if t.get("status") in ("open", "in_progress"))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Monitored Corridors", len(segments), f"Across {states_cnt} Indian States")
    with k2:
        render_kpi_card("High-Risk Roads", high_risk, "Flagged by Multi-Factor Engine")
    with k3:
        render_kpi_card("Citizen Complaints", len(complaints), f"{verified_cmp} Verified / Active")
    with k4:
        render_kpi_card("Pending Inspections", pending_insp, f"{len(hazards)} Hazard Observations")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_risk_distribution(segments), use_container_width=True)
    with c2:
        st.plotly_chart(plot_hazard_categories(hazards), use_container_width=True)

    st.plotly_chart(plot_data_completeness(segments), use_container_width=True)

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.markdown("### Top Priority Indian Corridors")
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
        st.markdown("### Quick Launch Workflows")
        if st.button("BhashaSetu: Speak Your Road Problem", use_container_width=True):
            navigate_to("Multilingual Complaint Center")
        if st.button("Indian Road Safety & Hotspot Map", use_container_width=True):
            navigate_to("Indian Road Safety Map")
        if st.button("Ask Sarvam 105B Authority Copilot", use_container_width=True):
            navigate_to("AI Authority Copilot")
        if st.button("Compute SafeRoute AI Alternatives", use_container_width=True):
            navigate_to("SafeRoute AI")
        if st.button("Simulate Engineering Interventions", use_container_width=True):
            navigate_to("Intervention Simulator")

    render_disclaimer(
        "Demo & Scientific Integrity Notice: Sample Indian highway/rural corridors and seeded incident records are "
        "clearly labelled demonstration datasets. ROADGUARD AI 3.0 is a preventive decision-support ecosystem, not an "
        "autonomous traffic enforcement or certified crash probability predictor."
    )
