"""Page 4: AI Road Vision (Image/Video Object Detection + Sarvam Vision Document OCR)."""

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
from integrations.sarvam_ai import SarvamClient


def render() -> None:
    st.markdown("## AI Road Vision & Inspection Document OCR")
    analyzer = RoadHazardVisionAnalyzer()
    caps = analyzer.get_pipeline_capabilities()
    st.caption(f"Road Detection Backend: `{caps['active_backend']}` | Ultralytics Installed: `{caps['ultralytics_installed']}`")

    tab_img, tab_vid, tab_doc = st.tabs(
        ["Road Image Detection", "Dashcam Video Frame Extraction", "Inspection Document OCR (Sarvam Vision)"]
    )

    segments = road_service.list_road_segments_enriched()
    seg_options = ["None"] + [s["segment_id"] for s in segments]

    with tab_img:
        uploaded = st.file_uploader(
            "Upload Road Photo (JPG, PNG, WEBP — EXIF stripped automatically)",
            type=["jpg", "jpeg", "png", "webp"],
            key="cv_v3_img",
        )
        if uploaded is not None:
            raw_bytes = uploaded.read()
            try:
                res = inspect_road_image(raw_bytes, uploaded.name, include_base64_overlay=True)
            except ImageValidationError as exc:
                st.error(str(exc))
                return

            if res["is_ai_model"]:
                st.success(f"**YOLO AI Detection:** {res['analysis_mode']}")
            else:
                st.warning(f"**Honest Fallback Mode:** {res['analysis_mode']} — {res['model_status_note']}")

            c1, c2 = st.columns(2)
            with c1:
                st.image(raw_bytes, caption="Uploaded Road Image (EXIF Stripped)", use_container_width=True)
            with c2:
                overlay = base64.b64decode(res["annotated_image_base64"])
                st.image(
                    Image.open(io.BytesIO(overlay)),
                    caption=f"Bounding Boxes (Estimated Severity: {res.get('overall_severity', 'Medium')})",
                    use_container_width=True,
                )

            if res.get("detections"):
                st.dataframe(res["detections"], use_container_width=True, hide_index=True)

            with st.form("cv_verify_v3"):
                default_idx = (
                    SUPPORTED_HAZARD_CLASSES.index(res["top_suggested_class"])
                    if res["top_suggested_class"] in SUPPORTED_HAZARD_CLASSES
                    else 0
                )
                confirmed = st.selectbox("Confirm / Correct Hazard Class", SUPPORTED_HAZARD_CLASSES, index=default_idx)
                seg_id = st.selectbox("Link to Corridor Segment", seg_options)
                sev = st.selectbox("Severity", ["Low", "Medium", "High"], index=1)
                notes = st.text_area("Verification Notes", value=f"Visual inspection: {res['top_suggested_class']}.")
                if st.form_submit_button("Verify & Save Hazard Observation", use_container_width=True):
                    _, clean_png = validate_and_sanitize_image(raw_bytes, uploaded.name)
                    s_id = None if seg_id == "None" else seg_id
                    user = st.session_state.get("auth_user")
                    img_id = road_service.save_analyzed_road_image(
                        uploaded.name, clean_png, res, segment_id=s_id,
                        user_id=user["id"] if user else None, confirmed_class=confirmed,
                    )
                    seg_obj = next((s for s in segments if s["segment_id"] == s_id), None)
                    rep = road_service.create_hazard_report(
                        {
                            "segment_id": s_id,
                            "latitude": seg_obj["latitude"] if seg_obj else 12.9716,
                            "longitude": seg_obj["longitude"] if seg_obj else 77.5946,
                            "hazard_type": confirmed,
                            "severity_hint": sev,
                            "description": notes,
                            "image_id": img_id,
                        },
                        user_id=user["id"] if user else None,
                    )
                    st.success(f"Saved Image #{img_id} and Hazard Report #{rep['id']} (`{rep['verification_status']}`).")

    with tab_vid:
        vid = st.file_uploader("Upload Road Survey Video (MP4, AVI, MOV, MKV — max 50 MB)", type=["mp4", "avi", "mov", "mkv"], key="cv_v3_vid")
        max_fr = st.slider("Sampled Frames", 2, 10, 4, 1)
        if vid is not None:
            try:
                vres = inspect_road_video(vid.read(), vid.name, max_frames=max_fr)
                st.success(f"Sampled {vres['sampled_frames_count']} frames (`{vres['decoder']}`) | Overall Severity: `{vres['overall_severity']}`")
                st.write("Detection Summary:", vres["detection_summary"])
                fcols = st.columns(min(3, len(vres["frames"])))
                for idx, fr in enumerate(vres["frames"]):
                    with fcols[idx % len(fcols)]:
                        st.image(Image.open(io.BytesIO(base64.b64decode(fr["annotated_image_base64"]))), caption=f"t={fr['timestamp_sec']}s | {fr['top_suggested_class']}", use_container_width=True)
            except VideoValidationError as exc:
                st.warning(str(exc))

    with tab_doc:
        st.info(
            "Sarvam Vision (`/doc-ai/v1`) extracts structured Markdown/tables from scanned government inspection PDFs and maintenance reports. "
            "It is **NOT** used as a substitute for road-image pothole object detection."
        )
        doc_file = st.file_uploader("Upload Scanned Inspection Report (PDF, PNG, JPG, DOCX)", type=["pdf", "png", "jpg", "jpeg", "docx"], key="sarvam_doc_up")
        doc_lang = st.selectbox("Document Language", ["en-IN", "hi-IN", "mr-IN", "ta-IN", "te-IN", "bn-IN", "kn-IN"])
        if doc_file is not None and st.button("Extract Document via Sarvam Vision", use_container_width=True):
            res_doc = SarvamClient().parse_inspection_document(doc_file.read(), doc_file.name, language_code=doc_lang)
            if res_doc.get("available"):
                st.success(f"Sarvam Vision job created: `{res_doc.get('job_id')}` (state: `{res_doc.get('job_state')}`).")
                st.json(res_doc["raw_response"])
            else:
                st.warning(res_doc.get("message", "Sarvam Vision unavailable without SARVAM_API_KEY."))

    render_disclaimer(
        "Scientific Honesty: Heuristic visual inspection is never labelled as deep learning. Custom trained YOLO weights (`roadguard_yolo.pt`) activate true YOLO inference when supplied."
    )
