"""Page 9: Smart What-If Road Safety Intervention Simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    plot_intervention_comparison,
    render_disclaimer,
    risk_badge_html,
)
from intelligence.intervention_simulator import INTERVENTION_CATALOG


def render() -> None:
    st.markdown("## Smart What-If Road Safety Intervention Simulator")
    st.caption(
        "Simulate pothole repair, streetlights, road signs, drainage, resurfacing, speed management, and safety barriers."
    )

    segments = road_service.list_road_segments_enriched()
    selected_id = st.selectbox(
        "Select Indian Corridor Segment",
        [s["segment_id"] for s in segments],
        format_func=lambda sid: next(
            (f"{s['segment_id']} — {s['name']} [{s.get('state')}] ({s['risk_tier']} | {s['risk_score']}/100)" for s in segments if s["segment_id"] == sid),
            sid,
        ),
    )
    seg = next(s for s in segments if s["segment_id"] == selected_id)

    selected_keys = []
    cols = st.columns(2)
    for idx, (key, info) in enumerate(INTERVENTION_CATALOG.items()):
        with cols[idx % 2]:
            if st.checkbox(f"{info['label']} ({info['cost_range_inr_lakhs']} | {info['feasibility']})", key=f"sim_v3_{key}"):
                selected_keys.append(key)

    user = st.session_state.get("auth_user")
    can_save = user is not None and user["role"] in ("analyst", "admin")
    save_scenario = st.checkbox("Save scenario to database (Analyst / Admin only)", value=False, disabled=not can_save)

    if st.button("Simulate Hypothetical Intervention Scenario", use_container_width=True):
        res = road_service.run_intervention_simulation(
            baseline_features=seg,
            selected_interventions=selected_keys,
            segment_id=selected_id,
            save_scenario=save_scenario and can_save,
            user_id=user["id"] if user else None,
        )
        base, sim = res["baseline_assessment"], res["simulated_assessment"]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"<div class='rg-panel'><h4>Existing Risk Index</h4>{risk_badge_html(base['risk_tier'])}<p>Score: <strong>{base['assessment_score']} / 100</strong></p></div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"<div class='rg-panel'><h4>Hypothetical Modified Index</h4>{risk_badge_html(sim['risk_tier'])}<p>Score: <strong>{sim['assessment_score']} / 100</strong> ({res['score_delta']:+.1f} | -{res['expected_risk_index_reduction_pct']}%)</p></div>", unsafe_allow_html=True)
        with c3:
            st.markdown(f"<div class='rg-panel'><h4>Cost & Feasibility</h4><p><strong>Cost:</strong> {res['estimated_cost_range']}<br/><strong>Feasibility:</strong> {res['implementation_feasibility']}</p></div>", unsafe_allow_html=True)

        st.plotly_chart(plot_intervention_comparison(base["assessment_score"], sim["assessment_score"], res["changed_factors"]), use_container_width=True)
        if res["changed_factors"]:
            st.dataframe(pd.DataFrame(res["changed_factors"]), use_container_width=True, hide_index=True)
        if res["selected_interventions"]:
            for item in res["selected_interventions"]:
                st.write(f"- **{item['label']}** ({item['cost_range_inr_lakhs']}): {item['assumption']}")

        render_disclaimer(res["disclaimer"])
    else:
        render_disclaimer(
            "Hypothetical Simulation Notice: Outcomes represent model/heuristic sensitivity under stated engineering assumptions—never proven real-world crash reductions."
        )
