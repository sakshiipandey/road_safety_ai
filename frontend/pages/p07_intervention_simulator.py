"""Page 7: What-If Road Safety Intervention Simulator."""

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
    st.markdown("## What-If Road Safety Intervention Simulator")
    st.caption(
        "Test hypothetical infrastructure and speed-management interventions on real corridor segments and inspect model sensitivity."
    )

    segments = road_service.list_road_segments_enriched()
    if not segments:
        st.info("No road segments loaded.")
        return

    selected_id = st.selectbox(
        "Select Corridor Segment",
        [s["segment_id"] for s in segments],
        format_func=lambda sid: next(
            (f"{s['segment_id']} — {s['name']} ({s['risk_tier']} | {s['risk_score']}/100)" for s in segments if s["segment_id"] == sid),
            sid,
        ),
    )
    seg = next(s for s in segments if s["segment_id"] == selected_id)

    st.markdown("### Select Hypothetical Interventions")
    selected_keys = []
    cols = st.columns(2)
    for idx, (key, info) in enumerate(INTERVENTION_CATALOG.items()):
        with cols[idx % 2]:
            if st.checkbox(
                f"{info['label']} (Cost: {info['cost_category']} | {info['feasibility']})",
                key=f"sim_{key}",
            ):
                selected_keys.append(key)

    user = st.session_state.get("auth_user")
    can_save = user is not None and user["role"] in ("analyst", "admin")
    save_scenario = st.checkbox(
        "Save scenario to database (Analyst / Admin only)",
        value=False,
        disabled=not can_save,
    )

    if st.button("Run Intervention Simulation", use_container_width=True):
        res = road_service.run_intervention_simulation(
            baseline_features=seg,
            selected_interventions=selected_keys,
            segment_id=selected_id,
            save_scenario=save_scenario and can_save,
            user_id=user["id"] if user else None,
        )

        base = res["baseline_assessment"]
        sim = res["simulated_assessment"]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="rg-panel">
                    <h4>Baseline Assessment</h4>
                    {risk_badge_html(base['risk_tier'])}
                    <p style="margin-top:0.5rem;">Score: <strong>{base['assessment_score']} / 100</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="rg-panel">
                    <h4>Simulated Post-Intervention</h4>
                    {risk_badge_html(sim['risk_tier'])}
                    <p style="margin-top:0.5rem;">Score: <strong>{sim['assessment_score']} / 100</strong>
                    (Delta: <strong>{res['score_delta']:+.1f}</strong>)</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="rg-panel">
                    <h4>Cost &amp; Feasibility</h4>
                    <p><strong>Cost Tier:</strong> {res['estimated_cost_category']}<br/>
                    <strong>Feasibility:</strong> {res['implementation_feasibility']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.plotly_chart(
            plot_intervention_comparison(
                base["assessment_score"], sim["assessment_score"], res["changed_factors"]
            ),
            use_container_width=True,
        )

        if res["changed_factors"]:
            st.markdown("#### Changed Contributing Factors")
            st.dataframe(pd.DataFrame(res["changed_factors"]), use_container_width=True, hide_index=True)

        if res["ml_sensitivity"]:
            ml_s = res["ml_sensitivity"]
            st.info(
                f"**ML Scenario Sensitivity:** High-risk probability shifted from "
                f"`{ml_s['before_high_prob']}` ({ml_s['before_tier']}) to "
                f"`{ml_s['after_high_prob']}` ({ml_s['after_tier']}). ({ml_s['note']})"
            )

        if res["selected_interventions"]:
            st.markdown("#### Documented Simulation Assumptions")
            for item in res["selected_interventions"]:
                st.write(f"- **{item['label']}**: {item['assumption']}")

        render_disclaimer(res["disclaimer"])
    else:
        render_disclaimer(
            "Hypothetical Scenario Notice: All outputs are model-based scenario sensitivity estimates, "
            "not causally validated accident reduction guarantees."
        )
