"""Page 5: Computer Vision Road Hazard Lab."""

from __future__ import annotations

import base64
import io

import streamlit as st
from PIL import Image

from backend.services import road_service
from computer_vision.detector import SUPPORTED_HAZARD_CLASSES
from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from frontend.components.ui_components import render_disclaimer


def render() -> None:
    st.markdown("## Computer Vision Road Hazard Inspection Lab")
    st.caption(
        "Upload a road surface photo for EXIF-stripped preprocessing, visual anomaly highlighting, and human-confirmed hazard reporting."
    )

    segments = road_service.list_road_segments_enriched()
    seg_options = ["None"] + [s["segment_id"] for s in segments]

    uploaded = st.file_uploader(
        "Upload Road Image (JPG, PNG, WEBP — max 10 MB)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is not None:
        raw_bytes = uploaded.read()
        try:
            res = inspect_road_image(raw_bytes, uploaded.name, include_base64_overlay=True)
        except ImageValidationError as exc:
            st.error(str(exc))
            return

        st.info(f"**Analysis Mode:** {res['analysis_mode']} — {res['model_status_note']}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Uploaded Road Image (EXIF Stripped)")
            st.image(raw_bytes, use_container_width=True)
        with c2:
            st.markdown("#### Visual Triage Overlay (Road Plane & Candidate Regions)")
            overlay_bytes = base64.b64decode(res["annotated_image_base64"])
            st.image(Image.open(io.BytesIO(overlay_bytes)), use_container_width=True)

        st.markdown("#### Visual Triage Scores (Review Required Before Reporting)")
        cols = st.columns(len(res["triage_scores"]))
        for col, (cls_name, score) in zip(cols, res["triage_scores"].items()):
            col.metric(cls_name, f"{int(score * 100)}%")

        with st.expander("Technical Image Metrics"):
            st.json(res["visual_metrics"])

        st.markdown("### Human Review & Hazard Confirmation")
        with st.form("cv_confirm_form"):
            default_idx = (
                SUPPORTED_HAZARD_CLASSES.index(res["top_suggested_class"])
                if res["top_suggested_class"] in SUPPORTED_HAZARD_CLASSES
                else 0
            )
            confirmed_class = st.selectbox(
                "Confirm or Correct Observed Hazard Class",
                SUPPORTED_HAZARD_CLASSES,
                index=default_idx,
            )
            linked_seg = st.selectbox("Link to Road Segment (Optional)", seg_options)
            severity = st.selectbox("Severity Assessment", ["Low", "Medium", "High"], index=1)
            notes = st.text_area(
                "Inspector / Reporter Notes",
                value=f"Visual triage detected {res['top_suggested_class']} (candidate boxes: {res['visual_metrics']['candidate_anomaly_regions']}).",
            )
            save_report = st.form_submit_button("Confirm & Save Observation as Hazard Report", use_container_width=True)

        if save_report:
            _, clean_png = validate_and_sanitize_image(raw_bytes, uploaded.name)
            seg_id = None if linked_seg == "None" else linked_seg
            user = st.session_state.get("auth_user")
            img_id = road_service.save_analyzed_road_image(
                filename=uploaded.name,
                sanitized_bytes=clean_png,
                analysis_result=res,
                segment_id=seg_id,
                user_id=user["id"] if user else None,
                confirmed_class=confirmed_class,
            )
            seg_obj = next((s for s in segments if s["segment_id"] == seg_id), None)
            lat = seg_obj["latitude"] if seg_obj else 12.9716
            lon = seg_obj["longitude"] if seg_obj else 77.5946
            report = road_service.create_hazard_report(
                {
                    "segment_id": seg_id,
                    "latitude": lat,
                    "longitude": lon,
                    "hazard_type": confirmed_class,
                    "severity_hint": severity,
                    "description": notes,
                    "image_id": img_id,
                },
                user_id=user["id"] if user else None,
            )
            st.success(
                f"Confirmed observation saved! Image ID #{img_id} linked to Hazard Report #{report['id']} (status: `{report['verification_status']}`)."
            )

    render_disclaimer(
        "Privacy & Scientific Integrity: Uploaded images have all EXIF/GPS metadata stripped before storage. "
        "Because no trained road-hazard CNN weights are loaded by default, visual triage scores are explicitly "
        "marked as Non-AI heuristic cues requiring human confirmation."
    )
