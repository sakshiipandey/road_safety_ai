"""Page 9: Authority Intelligence Center (Multi-Criteria Prioritization & Verification)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, risk_badge_html


def render() -> None:
    st.markdown("## Authority Intelligence & Inspection Center")
    st.caption(
        "Multi-criteria corridor prioritization (Risk + Evidence + Infrastructure Deficit + Feasibility + Data Confidence) and hazard verification."
    )

    ranked = road_service.get_prioritized_actions()

    st.markdown("### Road Inspection Priority Queue")
    if ranked:
        df_queue = pd.DataFrame(
            [
                {
                    "Rank": r["rank"],
                    "Segment": r["segment_id"],
                    "Corridor": r["name"],
                    "Priority Category": r["priority_category"],
                    "Priority Score": r["priority_score"],
                    "Risk Score": r["risk_score"],
                    "Data Confidence": f"{r['data_confidence_pct']}%",
                    "Recommended Inspection": r["recommended_inspection"],
                }
                for r in ranked
            ]
        )
        st.dataframe(df_queue, use_container_width=True, hide_index=True)

        sel_id = st.selectbox("Inspect Priority Evidence for Corridor", [r["segment_id"] for r in ranked])
        item = next(r for r in ranked if r["segment_id"] == sel_id)
        st.markdown(
            f"""
            <div class="rg-panel">
                <h4>#{item['rank']} — {item['segment_id']} ({item['name']})</h4>
                {risk_badge_html(item['risk_tier'])}
                <p style="margin-top:0.6rem;">
                    <strong>Priority Category:</strong> {item['priority_category']} ({item['priority_score']}/100)<br/>
                    <strong>Reason for Prioritization:</strong> {item['reason_for_prioritization']}<br/>
                    <strong>Main Contributing Factors:</strong> {', '.join(item['main_contributing_factors'])}<br/>
                    <strong>Supporting Evidence:</strong> Verified Hazards: {item['supporting_evidence']['verified_hazards']} |
                    Pending: {item['supporting_evidence']['pending_hazards']} |
                    Prior Incidents: {item['supporting_evidence']['historical_incidents']} |
                    Infra Deficit: {item['supporting_evidence']['infrastructure_deficit_score']} |
                    Feasibility: {item['supporting_evidence']['feasibility_score']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Hazard Verification Workflow (Analyst / Administrator)")
    user = st.session_state.get("auth_user")
    hazards = road_service.list_hazard_reports()

    if not user or user["role"] not in ("analyst", "admin"):
        st.warning(
            "Sign in via the sidebar as an **Analyst** (`analyst` / `Analyst@RoadGuard1!`) or **Administrator** (`admin` / `Admin@RoadGuard1!`) to verify or resolve hazard reports."
        )
    elif hazards:
        target_id = st.selectbox(
            "Select Hazard Report ID to Review",
            [h["id"] for h in hazards],
            format_func=lambda hid: next(
                (f"#{h['id']} — {h['hazard_type']} ({h['verification_status']}) [{h['segment_id'] or 'Geo'}]" for h in hazards if h["id"] == hid),
                str(hid),
            ),
        )
        new_status = st.selectbox("Verification Decision", ["verified", "resolved", "rejected", "pending"])
        notes = st.text_input("Authority Review Notes", placeholder="Field inspection reference or verification rationale...")
        if st.button("Update Hazard Verification Status", use_container_width=True):
            updated = road_service.verify_hazard_report(
                hazard_id=target_id,
                new_status=new_status,
                verifier_user_id=user["id"],
                notes=notes.strip() or None,
            )
            if updated:
                st.success(f"Hazard #{target_id} updated to `{updated['verification_status']}`.")
                st.rerun()

    render_disclaimer(
        "Prioritization Methodology: 35% Risk Index + 20% Corroborating Evidence + 20% Infrastructure Deficit + "
        "15% Intervention Feasibility + 10% Data Confidence."
    )
