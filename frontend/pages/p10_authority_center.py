"""Page 10: Authority Action Center (Prioritization, Task Assignment & Hazard Verification)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, risk_badge_html


def render() -> None:
    st.markdown("## Authority Action Center")
    st.caption(
        "Multi-criteria corridor prioritization, field inspection task assignment, hazard verification, and citizen reporting."
    )

    tab_queue, tab_tasks, tab_hazards = st.tabs(
        ["Priority Inspection Queue", "Inspection Task Assignment", "Hazard Verification & Reporting"]
    )

    ranked = road_service.get_prioritized_actions()
    user = st.session_state.get("auth_user")
    is_authority = user is not None and user["role"] in ("analyst", "admin")

    with tab_queue:
        if ranked:
            df_q = pd.DataFrame(
                [
                    {
                        "Rank": r["rank"],
                        "Segment": r["segment_id"],
                        "Corridor": r["name"],
                        "Priority": r["priority_category"],
                        "Priority Score": r["priority_score"],
                        "Risk Score": r["risk_score"],
                        "Est. Cost": r["estimated_intervention_cost"],
                        "Confidence": f"{r['data_confidence_pct']}%",
                        "Recommended Inspection": r["recommended_inspection"],
                    }
                    for r in ranked
                ]
            )
            st.dataframe(df_q, use_container_width=True, hide_index=True)

            sel_id = st.selectbox("Inspect Priority Rationale & Evidence", [r["segment_id"] for r in ranked])
            item = next(r for r in ranked if r["segment_id"] == sel_id)
            st.markdown(
                f"""
                <div class="rg-panel">
                    <h4>#{item['rank']} — {item['segment_id']} ({item['name']})</h4>
                    {risk_badge_html(item['risk_tier'])}
                    <p style="margin-top:0.6rem;">
                        <strong>WHY Prioritized:</strong> {item['reason_for_prioritization']}<br/>
                        <strong>Drivers:</strong> {', '.join(item['main_contributing_factors'])}<br/>
                        <strong>Est. Cost Band:</strong> {item['estimated_intervention_cost']} |
                        <strong>Evidence:</strong> Verified Hazards={item['supporting_evidence']['verified_hazards']},
                        Pending={item['supporting_evidence']['pending_hazards']},
                        Incidents={item['supporting_evidence']['historical_incidents']},
                        Infra Deficit={item['supporting_evidence']['infrastructure_deficit_score']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_tasks:
        tasks = road_service.list_inspection_tasks()
        if tasks:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": t["id"],
                            "Segment": t["segment_id"],
                            "Title": t["title"],
                            "Priority": t["priority_category"],
                            "Assigned To": t["assigned_to"],
                            "Status": t["status"],
                            "Due Date": t["due_date"] or "-",
                        }
                        for t in tasks
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        if not is_authority:
            st.warning("Sign in as Analyst (`analyst`) or Administrator (`admin`) in the sidebar to assign or update inspection tasks.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                with st.form("assign_task_form"):
                    st.markdown("#### Assign New Inspection Task")
                    seg_id = st.selectbox("Target Segment", [r["segment_id"] for r in ranked])
                    title = st.text_input("Task Title", value="Conduct curve signage & pavement drainage audit")
                    prio = st.selectbox("Priority Category", ["Critical", "High", "Medium", "Low"], index=1)
                    assignee = st.text_input("Assign To Team / Engineer", value="District Highway Safety Unit")
                    due = st.text_input("Target Date (YYYY-MM-DD)", value="2027-01-15")
                    notes = st.text_area("Field Instructions", value="Capture timestamped photos and measure shoulder width.")
                    if st.form_submit_button("Assign Inspection Task", use_container_width=True):
                        created = road_service.create_inspection_task(
                            {
                                "segment_id": seg_id,
                                "title": title,
                                "priority_category": prio,
                                "assigned_to": assignee,
                                "due_date": due,
                                "notes": notes,
                            },
                            assigned_by_user_id=user["id"],
                        )
                        st.success(f"Inspection Task #{created['id']} assigned to {created['assigned_to']}.")
                        st.rerun()

            with c2:
                if tasks:
                    with st.form("update_task_form"):
                        st.markdown("#### Update Inspection Status")
                        tid = st.selectbox(
                            "Select Task ID",
                            [t["id"] for t in tasks],
                            format_func=lambda x: next((f"#{t['id']} — {t['segment_id']} ({t['status']})" for t in tasks if t["id"] == x), str(x)),
                        )
                        new_st = st.selectbox("New Status", ["open", "in_progress", "completed", "deferred"])
                        upd_notes = st.text_input("Progress Notes")
                        if st.form_submit_button("Update Task Status", use_container_width=True):
                            road_service.update_inspection_task(tid, new_st, notes=upd_notes or None)
                            st.success(f"Task #{tid} updated to `{new_st}`.")
                            st.rerun()

    with tab_hazards:
        hazards = road_service.list_hazard_reports()
        if hazards:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": h["id"],
                            "Segment": h["segment_id"] or "Geo Pin",
                            "Hazard": h["hazard_type"],
                            "Severity": h["severity_hint"],
                            "Status": h["verification_status"],
                            "Description": h["description"],
                        }
                        for h in hazards
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        if is_authority and hazards:
            with st.form("verify_hazard_v2_form"):
                hid = st.selectbox("Review Hazard Report ID", [h["id"] for h in hazards])
                v_stat = st.selectbox("Decision", ["verified", "resolved", "rejected", "pending"])
                v_note = st.text_input("Verification Notes")
                if st.form_submit_button("Update Hazard Verification", use_container_width=True):
                    road_service.verify_hazard_report(hid, v_stat, user["id"], notes=v_note or None)
                    st.success(f"Hazard #{hid} updated to `{v_stat}`.")
                    st.rerun()

        with st.expander("Submit New Privacy-Safe Road Hazard Observation"):
            with st.form("public_hazard_submit_v2"):
                seg_opt = st.selectbox("Nearest Segment", ["None"] + [r["segment_id"] for r in ranked])
                h_type = st.selectbox(
                    "Hazard Type",
                    ["Potholes", "Damaged Road Surface", "Cracks", "Waterlogging", "Missing Curve Signage", "Inadequate Lighting", "Road Obstruction"],
                )
                sev = st.selectbox("Severity", ["Low", "Medium", "High"], index=1)
                desc = st.text_area("Observation Description (No personal details)")
                if st.form_submit_button("Submit Hazard Report", use_container_width=True):
                    if len(desc.strip()) < 5:
                        st.error("Description must be at least 5 characters.")
                    else:
                        seg_obj = next((s for s in road_service.list_road_segments_enriched() if s["segment_id"] == seg_opt), None)
                        created = road_service.create_hazard_report(
                            {
                                "segment_id": None if seg_opt == "None" else seg_opt,
                                "latitude": seg_obj["latitude"] if seg_obj else 12.9716,
                                "longitude": seg_obj["longitude"] if seg_obj else 77.5946,
                                "hazard_type": h_type,
                                "severity_hint": sev,
                                "description": desc.strip(),
                            },
                            user_id=user["id"] if user else None,
                        )
                        st.success(f"Submitted Hazard Report #{created['id']} (`{created['verification_status']}`).")

    render_disclaimer(
        "Prioritization Weights: 30% Risk Index + 20% Evidence + 20% Infrastructure Deficit + 10% Feasibility + "
        "10% Cost Efficiency + 10% Data Confidence."
    )
