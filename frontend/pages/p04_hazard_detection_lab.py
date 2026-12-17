"""Page 4: Road Hazard Detection Lab (Image & Video YOLO/ONNX + Honest Triage)."""

from __future__ import annotations

import base64
import io

import streamlit as st
from PIL import Image

from backend.services import road_service
from computer_vision.detector import SUPPORTED_HAZARD_CLASSES, RoadHazardVisionAnalyzer
from computer_vision.inference import inspect_road_image, inspect_road_video
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from computer_vision.video_processor import VideoValidationError
from frontend.components.ui_components import render_disclaimer


def render() -> None:
    st.markdown("## Real-Time Road Hazard Detection Lab (Image & Video)")
    analyzer = RoadHazardVisionAnalyzer()
    caps = analyzer.get_pipeline_capabilities()
    st.caption(f"Active CV Backend: `{caps['active_backend']}` | Ultralytics Installed: `{caps['ultralytics_installed']}`")

    tab_img, tab_vid = st.tabs(["Image Hazard Inspection", "Video Survey Frame Extraction"])

    segments = road_service.list_road_segments_enriched()
    seg_options = ["None"] + [s["segment_id"] for s in segments]

    with tab_img:
        uploaded = st.file_uploader(
            "Upload Road Image (JPG, PNG, WEBP — max 10 MB)",
            type=["jpg", "jpeg", "png", "webp"],
            key="cv_img_upload",
        )
        if uploaded is not None:
            raw_bytes = uploaded.read()
            try:
                res = inspect_road_image(raw_bytes, uploaded.name, include_base64_overlay=True)
            except ImageValidationError as exc:
                st.error(str(exc))
                return

            if res["is_ai_model"]:
                st.success(f"**AI Model Active:** {res['analysis_mode']} — {res['model_status_note']}")
            else:
                st.warning(f"**Honest Fallback Mode:** {res['analysis_mode']} — {res['model_status_note']}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Original Image (EXIF Stripped)")
                st.image(raw_bytes, use_container_width=True)
            with c2:
                st.markdown(f"#### Bounding Box Detections (Severity: `{res.get('overall_severity', 'Medium')}`)")
                overlay_bytes = base64.b64decode(res["annotated_image_base64"])
                st.image(Image.open(io.BytesIO(overlay_bytes)), use_container_width=True)

            if res.get("detections"):
                st.markdown("#### Detected Regions & Severity Classification")
                st.dataframe(res["detections"], use_container_width=True, hide_index=True)

            cols = st.columns(len(res["triage_scores"]))
            for col, (cls_name, score) in zip(cols, res["triage_scores"].items()):
                col.metric(cls_name, f"{int(score * 100)}%")

            st.markdown("### Human Verification & Hazard Report Submission")
            with st.form("cv_confirm_form_v2"):
                default_idx = (
                    SUPPORTED_HAZARD_CLASSES.index(res["top_suggested_class"])
                    if res["top_suggested_class"] in SUPPORTED_HAZARD_CLASSES
                    else 0
                )
                confirmed_class = st.selectbox("Confirm / Correct Hazard Class", SUPPORTED_HAZARD_CLASSES, index=default_idx)
                linked_seg = st.selectbox("Link to Road Segment", seg_options)
                severity = st.selectbox("Severity Classification", ["Low", "Medium", "High"], index=1)
                notes = st.text_area(
                    "Inspector Verification Notes",
                    value=f"Detection review: {res['top_suggested_class']} ({len(res.get('detections', []))} region(s)).",
                )
                save_btn = st.form_submit_button("Verify & Save Observation", use_container_width=True)

            if save_btn:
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
                report = road_service.create_hazard_report(
                    {
                        "segment_id": seg_id,
                        "latitude": seg_obj["latitude"] if seg_obj else 12.9716,
                        "longitude": seg_obj["longitude"] if seg_obj else 77.5946,
                        "hazard_type": confirmed_class,
                        "severity_hint": severity,
                        "description": notes,
                        "image_id": img_id,
                    },
                    user_id=user["id"] if user else None,
                )
                st.success(f"Saved Image #{img_id} and Hazard Report #{report['id']} (`{report['verification_status']}`).")

    with tab_vid:
        vid_file = st.file_uploader(
            "Upload Dashcam / Road Survey Video (MP4, AVI, MOV, MKV — max 50 MB)",
            type=["mp4", "avi", "mov", "mkv"],
            key="cv_vid_upload",
        )
        max_frames = st.slider("Frames to Sample", 2, 10, 4, 1)
        if vid_file is not None:
            try:
                vres = inspect_road_video(vid_file.read(), vid_file.name, max_frames=max_frames)
                st.success(
                    f"Extracted {vres['sampled_frames_count']} frames (decoder: `{vres['decoder']}`, "
                    f"overall severity: `{vres['overall_severity']}`)."
                )
                st.write("**Detection Summary:**", vres["detection_summary"])
                fcols = st.columns(min(3, len(vres["frames"])))
                for idx, fr in enumerate(vres["frames"]):
                    with fcols[idx % len(fcols)]:
                        img_b = base64.b64decode(fr["annotated_image_base64"])
                        st.image(
                            Image.open(io.BytesIO(img_b)),
                            caption=f"t={fr['timestamp_sec']}s | {fr['top_suggested_class']} [{fr['overall_severity']}]",
                            use_container_width=True,
                        )
            except VideoValidationError as exc:
                st.warning(str(exc))

    render_disclaimer(
        "Scientific Honesty & Privacy: EXIF/GPS metadata is stripped from uploaded images. Unless custom trained "
        "YOLO hazard weights (`roadguard_yolo.pt`) are supplied, detections are explicitly flagged as heuristic visual triage requiring human verification."
    )
