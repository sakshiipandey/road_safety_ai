"""Page 2: Intelligence Dashboard — Live Database Metrics & Plotly Analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    plot_data_completeness,
    plot_hazard_categories,
    plot_risk_distribution,
    render_disclaimer,
    render_kpi_card,
)


def render() -> None:
    st.markdown("## Command Intelligence Dashboard")
    st.caption("All metrics and visualizations are computed directly from live database records.")

    segments = road_service.list_road_segments_enriched()
    hazards = road_service.list_hazard_reports()
    ranked = road_service.get_prioritized_actions()

    high_count = sum(1 for s in segments if s.get("risk_tier") == "High")
    avg_comp = (
        round(sum(s.get("data_completeness_pct", 0.0) for s in segments) / len(segments), 1)
        if segments
        else 0.0
    )
    verified_hazards = sum(1 for h in hazards if h.get("verification_status") == "verified")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Segments Analyzed", len(segments), "Rural & Highway Corridors")
    with c2:
        render_kpi_card("High-Risk Segments", high_count, "Requiring Priority Review")
    with c3:
        render_kpi_card("Hazard Reports", len(hazards), f"{verified_hazards} Verified by Analysts")
    with c4:
        render_kpi_card("Avg Data Coverage", f"{avg_comp}%", "Attribute Completeness")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_risk_distribution(segments), use_container_width=True)
    with col2:
        st.plotly_chart(plot_hazard_categories(hazards), use_container_width=True)

    st.plotly_chart(plot_data_completeness(segments), use_container_width=True)

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.markdown("### Priority Inspection Locations")
        if ranked:
            df_rank = pd.DataFrame(
                [
                    {
                        "Rank": r["rank"],
                        "Segment": r["segment_id"],
                        "Name": r["name"],
                        "Priority": r["priority_category"],
                        "Priority Score": r["priority_score"],
                        "Risk Tier": r["risk_tier"],
                    }
                    for r in ranked
                ]
            )
            st.dataframe(df_rank, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("### Latest Hazard Observations")
        if hazards:
            df_haz = pd.DataFrame(
                [
                    {
                        "ID": h["id"],
                        "Segment": h["segment_id"] or "Geo Pin",
                        "Hazard": h["hazard_type"],
                        "Severity": h["severity_hint"],
                        "Status": h["verification_status"],
                    }
                    for h in hazards[:8]
                ]
            )
            st.dataframe(df_haz, use_container_width=True, hide_index=True)
        else:
            st.info("No hazard reports logged yet.")

    render_disclaimer(
        "Dashboard values reflect segments and observations stored in the local ROADGUARD AI SQLite database."
    )
