"""Page 10: Inspection Priority Center & Authority Action Queue."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, risk_badge_html


def render() -> None:
    st.markdown("## Inspection Priority Center")
    st.caption(
        "Filter road corridors by State, District, Priority Score, and Risk Tier. Assign inspections, update maintenance tasks, and verify hazards."
    )

    segments = road_service.list_road_segments_enriched()
    seg_lookup = {s["segment_id"]: s for s in segments}
    ranked = road_service.get_prioritized_actions()

    f1, f2, f3, f4 = st.columns(4)
    states = ["All"] + sorted({s.get("state", "Karnataka") for s in segments})
    sel_state = f1.selectbox("Filter State", states, key="prio_state")
    districts = ["All"] + sorted({s.get("district", "-") for s in segments if sel_state == "All" or s.get("state") == sel_state})
    sel_dist = f2.selectbox("Filter District", districts, key="prio_dist")
    sel_prio = f3.selectbox("Priority Category", ["All", "Critical", "High", "Medium", "Low"], key="prio_cat")
    min_score = f4.slider("Min Priority Score", 0, 90, 0, 5)

    filtered_rank = []
    for r in ranked:
        s = seg_lookup.get(r["segment_id"], {})
        if sel_state != "All" and s.get("state") != sel_state:
            continue
        if sel_dist != "All" and s.get("district") != sel_dist:
            continue
        if sel_prio != "All" and r["priority_category"] != sel_prio:
            continue
        if r["priority_score"] < min_score:
            continue
        filtered_rank.append(r)

    tab_queue, tab_tasks, tab_hazards = st.tabs(["Priority Ranking", "Inspection Tasks", "Hazard Verification"])
    user = st.session_state.get("auth_user")
    is_authority = user is not None and user["role"] in ("analyst", "admin")

    with tab_queue:
        if filtered_rank:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Rank": r["rank"],
                            "Segment": r["segment_id"],
                            "State": seg_lookup.get(r["segment_id"], {}).get("state", "-"),
                            "District": seg_lookup.get(r["segment_id"], {}).get("district", "-"),
                            "Priority": r["priority_category"],
                            "Priority Score": r["priority_score"],
                            "Risk": f"{r['risk_tier']} ({r['risk_score']})",
                            "Est. Cost": r["estimated_intervention_cost"],
                            "Action": r["recommended_inspection"],
                        }
                        for r in filtered_rank
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            sel = st.selectbox("Inspect Priority Rationale", [r["segment_id"] for r in filtered_rank])
            item = next(r for r in filtered_rank if r["segment_id"] == sel)
            st.markdown(
                f"<div class='rg-panel'><h4>#{item['rank']} {item['segment_id']} — {item['name']}</h4>{risk_badge_html(item['risk_tier'])}"
                f"<p><strong>WHY Prioritized:</strong> {item['reason_for_prioritization']}<br/>"
                f"<strong>Evidence:</strong> Verified Hazards={item['supporting_evidence']['verified_hazards']}, "
                f"Incidents={item['supporting_evidence']['historical_incidents']}, Confidence={item['data_confidence_pct']}%</p></div>",
                unsafe_allow_html=True,
            )

    with tab_tasks:
        tasks = road_service.list_inspection_tasks()
        if tasks:
            st.dataframe(pd.DataFrame(tasks)[["id", "segment_id", "title", "priority_category", "assigned_to", "status", "due_date"]], use_container_width=True, hide_index=True)

        if not is_authority:
            st.warning("Sign in as Analyst (`analyst`) or Admin (`admin`) to assign or update inspection tasks.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                with st.form("assign_task_v3"):
                    seg_id = st.selectbox("Segment", [r["segment_id"] for r in ranked])
                    title = st.text_input("Inspection / Maintenance Task", value="Verify signage, drainage & edge pavement")
                    prio = st.selectbox("Priority", ["Critical", "High", "Medium", "Low"], index=1)
                    assignee = st.text_input("Assign To", value="District PWD Engineering Team")
                    due = st.text_input("Target Date", value="2027-01-20")
                    if st.form_submit_button("Assign Inspection Task", use_container_width=True):
                        created = road_service.create_inspection_task(
                            {"segment_id": seg_id, "title": title, "priority_category": prio, "assigned_to": assignee, "due_date": due},
                            assigned_by_user_id=user["id"],
                        )
                        st.success(f"Task #{created['id']} assigned.")
                        st.rerun()
            with c2:
                if tasks:
                    with st.form("update_task_v3"):
                        tid = st.selectbox("Task ID", [t["id"] for t in tasks])
                        st_new = st.selectbox("Status", ["open", "in_progress", "completed", "deferred"])
                        note = st.text_input("Inspection Update Notes")
                        if st.form_submit_button("Update Task Status", use_container_width=True):
                            road_service.update_inspection_task(tid, st_new, notes=note or None)
                            st.success(f"Task #{tid} updated to `{st_new}`.")
                            st.rerun()

    with tab_hazards:
        hazards = road_service.list_hazard_reports()
        if hazards:
            st.dataframe(pd.DataFrame(hazards)[["id", "segment_id", "hazard_type", "severity_hint", "verification_status", "description"]], use_container_width=True, hide_index=True)
        if is_authority and hazards:
            with st.form("verify_haz_v3"):
                hid = st.selectbox("Hazard ID", [h["id"] for h in hazards])
                dec = st.selectbox("Verification Decision", ["verified", "resolved", "rejected", "pending"])
                vnote = st.text_input("Authority Notes")
                if st.form_submit_button("Update Hazard Status", use_container_width=True):
                    road_service.verify_hazard_report(hid, dec, user["id"], notes=vnote or None)
                    st.success(f"Hazard #{hid} updated.")
                    st.rerun()

    render_disclaimer(
        "Authority Governance Notice: ROADGUARD AI 3.0 does not claim live automated integration with external government portals; "
        "all inspection assignments and hazard verifications operate on your local/hosted ROADGUARD database with RBAC."
    )
