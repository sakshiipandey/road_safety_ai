"""Page 8: Privacy-Conscious Road Hazard Reporting."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from frontend.components.ui_components import render_disclaimer


def render() -> None:
    st.markdown("## Road Hazard Reporting & Tracking")
    st.caption(
        "Submit road surface defects, missing signage, or waterlogging observations without exposing personal details."
    )

    segments = road_service.list_road_segments_enriched()
    seg_map = {s["segment_id"]: s for s in segments}

    with st.form("hazard_report_form"):
        c1, c2 = st.columns(2)
        with c1:
            sel_seg = st.selectbox("Nearest Road Segment (Optional)", ["None"] + list(seg_map.keys()))
            default_lat = seg_map[sel_seg]["latitude"] if sel_seg in seg_map else 12.9716
            default_lon = seg_map[sel_seg]["longitude"] if sel_seg in seg_map else 77.5946
            lat = st.number_input("Latitude", -90.0, 90.0, float(default_lat), format="%.5f")
            lon = st.number_input("Longitude", -180.0, 180.0, float(default_lon), format="%.5f")
        with c2:
            hazard_type = st.selectbox(
                "Hazard Type",
                [
                    "Potholes",
                    "Damaged Road Surface",
                    "Cracks",
                    "Waterlogging",
                    "Missing Curve Signage",
                    "Inadequate Lighting",
                    "Visible Obstruction",
                ],
            )
            severity = st.selectbox("Severity Hint", ["Low", "Medium", "High"], index=1)
            photo = st.file_uploader(
                "Optional Evidence Photo (EXIF metadata stripped)",
                type=["jpg", "jpeg", "png", "webp"],
            )

        description = st.text_area(
            "Hazard Description (Avoid entering personal names, phone numbers, or license plates)",
            placeholder="Describe location landmark, road edge damage, or visibility issue...",
        )
        submitted = st.form_submit_button("Submit Hazard Report", use_container_width=True)

    if submitted:
        if len(description.strip()) < 5:
            st.error("Please enter a concise description (at least 5 characters).")
        else:
            user = st.session_state.get("auth_user")
            img_id = None
            if photo is not None:
                raw_bytes = photo.read()
                try:
                    analysis = inspect_road_image(raw_bytes, photo.name, include_base64_overlay=False)
                    _, clean_png = validate_and_sanitize_image(raw_bytes, photo.name)
                    img_id = road_service.save_analyzed_road_image(
                        filename=photo.name,
                        sanitized_bytes=clean_png,
                        analysis_result=analysis,
                        segment_id=None if sel_seg == "None" else sel_seg,
                        user_id=user["id"] if user else None,
                        confirmed_class=hazard_type,
                    )
                except ImageValidationError as exc:
                    st.error(f"Image validation failed: {exc}")
                    return

            created = road_service.create_hazard_report(
                {
                    "segment_id": None if sel_seg == "None" else sel_seg,
                    "latitude": lat,
                    "longitude": lon,
                    "hazard_type": hazard_type,
                    "severity_hint": severity,
                    "description": description.strip(),
                    "image_id": img_id,
                },
                user_id=user["id"] if user else None,
            )
            st.success(
                f"Hazard Report #{created['id']} logged with status `{created['verification_status']}`."
            )

    st.markdown("### Hazard Report Tracking Board")
    status_filter = st.selectbox("Filter by Status", ["All", "pending", "verified", "resolved", "rejected"])
    hazards = road_service.list_hazard_reports(status_filter=status_filter)
    if hazards:
        df = pd.DataFrame(
            [
                {
                    "ID": h["id"],
                    "Segment": h["segment_id"] or "Geo Pin",
                    "Hazard": h["hazard_type"],
                    "Severity": h["severity_hint"],
                    "Status": h["verification_status"],
                    "Description": h["description"],
                    "Reported At": h["created_at"][:19],
                }
                for h in hazards
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    render_disclaimer(
        "Privacy Policy: Public reports do not store reporter identities when submitted anonymously, "
        "and uploaded photos automatically strip EXIF camera/GPS metadata."
    )
