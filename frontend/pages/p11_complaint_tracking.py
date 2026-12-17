"""Page 11: Multilingual Complaint Tracking & Verification Lifecycle."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from frontend.components.ui_components import render_disclaimer
from intelligence.complaint_workflow import COMPLAINT_STATUSES
from intelligence.multilingual import COMPLAINT_CATEGORIES, SUPPORTED_LANGUAGES, MultilingualService


def render() -> None:
    st.markdown("## Complaint Tracking & Authority Lifecycle")
    st.caption(
        "Track citizen complaints by code (`RG-CMP-YYYY-XXXX`), filter by State/District/Category/Status, verify complaints, and attach after-repair photos."
    )

    f1, f2, f3, f4 = st.columns(4)
    all_cmp = road_service.list_complaints()
    states = ["All"] + sorted({c.get("state", "Karnataka") for c in all_cmp})
    sel_st = f1.selectbox("State", states, key="ct_state")
    dists = ["All"] + sorted({c.get("district", "-") for c in all_cmp if sel_st == "All" or c.get("state") == sel_st})
    sel_dist = f2.selectbox("District", dists, key="ct_dist")
    sel_cat = f3.selectbox("Category", ["All"] + COMPLAINT_CATEGORIES, key="ct_cat")
    sel_stat = f4.selectbox("Status", ["All"] + COMPLAINT_STATUSES, key="ct_stat")

    filtered = road_service.list_complaints(state=sel_st, district=sel_dist, category=sel_cat, status_filter=sel_stat)

    code_lookup = st.text_input("Track Specific Complaint Code (e.g., RG-CMP-2026-0001)")
    if code_lookup.strip():
        found = road_service.get_complaint_by_code(code_lookup.strip())
        if found:
            st.success(f"**{found['complaint_code']}** — Status: **`{found['status']}`** | Category: `{found['category']}` | {found['district']}, {found['state']}")
            st.write(f"**Original ({found['language_code']}):** {found['original_text']}")
            st.write(f"**English Summary:** {found['english_summary']}")
            if found.get("assigned_to"):
                st.write(f"**Assigned Unit:** {found['assigned_to']}")
        else:
            st.warning("Complaint code not found.")

    if filtered:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": c["id"],
                        "Code": c["complaint_code"],
                        "Status": c["status"],
                        "Language": c["language_code"],
                        "Category": c["category"],
                        "Severity": c["severity_hint"],
                        "District": c["district"],
                        "State": c["state"],
                        "GPS Consent": "Yes" if c["location_consent"] else "No",
                        "English Summary": c["english_summary"],
                    }
                    for c in filtered
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Translate selected complaint status update for citizen
        with st.expander("Translate Complaint Summary into Citizen Language (Sarvam Translate)"):
            sel_code = st.selectbox("Select Complaint", [c["complaint_code"] for c in filtered])
            tgt_lang = st.selectbox("Target Language", list(SUPPORTED_LANGUAGES.keys()), index=0)
            if st.button("Translate Summary"):
                cmp_obj = next(c for c in filtered if c["complaint_code"] == sel_code)
                msg = f"Complaint {cmp_obj['complaint_code']} for {cmp_obj['category']} is currently {cmp_obj['status']}."
                tr = MultilingualService().translate_preserving_terms(msg, "en-IN", tgt_lang)
                st.info(f"**Translated ({tr.get('provider_mode')}):** {tr.get('translated_text')}")

    user = st.session_state.get("auth_user")
    if user and user["role"] in ("analyst", "admin") and filtered:
        st.markdown("### Authority Verification, Assignment & After-Photo Upload")
        with st.form("cmp_authority_update"):
            target_id = st.selectbox(
                "Select Complaint",
                [c["id"] for c in filtered],
                format_func=lambda cid: next((f"#{c['id']} {c['complaint_code']} ({c['status']})" for c in filtered if c["id"] == cid), str(cid)),
            )
            new_status = st.selectbox("Lifecycle Status", COMPLAINT_STATUSES)
            assigned_to = st.text_input("Assign Maintenance Team", value="District PWD Response Unit")
            notes = st.text_input("Verification / Resolution Notes")
            after_photo = st.file_uploader("Upload After-Repair Photo (Optional — EXIF stripped)", type=["jpg", "jpeg", "png", "webp"])
            if st.form_submit_button("Update Complaint Lifecycle", use_container_width=True):
                after_img_id = None
                if after_photo is not None:
                    raw = after_photo.read()
                    try:
                        cv_res = inspect_road_image(raw, after_photo.name, include_base64_overlay=False)
                        _, clean_png = validate_and_sanitize_image(raw, after_photo.name)
                        after_img_id = road_service.save_analyzed_road_image(
                            after_photo.name, clean_png, cv_res, user_id=user["id"], confirmed_class="Normal Road Surface"
                        )
                    except ImageValidationError as exc:
                        st.error(str(exc))
                        return
                road_service.update_complaint_status(
                    complaint_id=target_id,
                    new_status=new_status,
                    verifier_user_id=user["id"],
                    assigned_to=assigned_to.strip() or None,
                    verification_notes=notes.strip() or None,
                    after_image_id=after_img_id,
                )
                st.success(f"Complaint #{target_id} updated to `{new_status}`.")
                st.rerun()
    elif not user or user["role"] not in ("analyst", "admin"):
        st.caption("Sign in as Analyst or Admin in the sidebar to verify, assign, or resolve citizen complaints.")

    render_disclaimer(
        "Unverified citizen complaints enter as `Submitted` and require explicit human verification before upgrading to `Verified`."
    )
