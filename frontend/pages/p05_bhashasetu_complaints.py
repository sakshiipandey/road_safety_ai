"""Page 5: BHASHASETU — Multilingual Citizen Road Safety Experience & Voice-to-Action."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import play_base64_audio, render_disclaimer
from integrations.sarvam_ai import BULBUL_SPEAKERS
from intelligence.complaint_workflow import VoiceToActionComplaintEngine
from intelligence.multilingual import COMPLAINT_CATEGORIES, SUPPORTED_LANGUAGES, get_ui_text


def render() -> None:
    ui_lang = st.session_state.get("ui_lang", "en-IN")
    strings = get_ui_text(ui_lang)

    st.markdown(
        f"""
        <div class="rg-hero">
            <span class="rg-badge">BHASHASETU • SARVAM SAARAS V4 + SARVAM 105B + BULBUL V4 FLASH</span>
            <h1>{strings['bhashasetu_title']}</h1>
            <p>{strings['bhashasetu_sub']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_lang, c_spk, c_mode = st.columns(3)
    lang_keys = list(SUPPORTED_LANGUAGES.keys())
    sel_lang = c_lang.selectbox(
        "Citizen Language / भाषा चुनें",
        lang_keys,
        index=lang_keys.index(ui_lang) if ui_lang in lang_keys else 0,
        format_func=lambda k: f"{SUPPORTED_LANGUAGES[k]['native_name']} ({SUPPORTED_LANGUAGES[k]['name']})",
    )
    speaker = c_spk.selectbox("Bulbul v4 Flash Voice", BULBUL_SPEAKERS, index=0)
    stt_mode = c_mode.selectbox("Saaras v4 Mode", ["transcribe", "codemix", "translit", "translate"], index=0)

    lang_meta = SUPPORTED_LANGUAGES[sel_lang]
    if not lang_meta.get("tts_supported", True):
        st.info(f"Note: Voice output is not supported by Bulbul v4 Flash for {lang_meta['name']}; translated text confirmation will be shown instead.")

    st.caption(strings["ephemeral_note"])

    # Microphone input (`streamlit_mic_recorder`) + audio file fallback
    audio_bytes = None
    audio_name = "mic_recording.wav"
    col_mic, col_up = st.columns([1.0, 1.0])
    with col_mic:
        st.markdown("#### Speak via Microphone")
        try:
            from streamlit_mic_recorder import mic_recorder  # type: ignore

            mic_out = mic_recorder(
                start_prompt="Record Road Problem",
                stop_prompt="Stop Recording",
                just_once=True,
                key="bhashasetu_mic",
            )
            if mic_out and mic_out.get("bytes"):
                audio_bytes = mic_out["bytes"]
                audio_name = "mic_recording.webm"
                st.success("Captured microphone audio in-memory (0s server retention).")
        except Exception:
            st.caption("Browser microphone widget unavailable; use audio upload or text input.")

    with col_up:
        aud_file = st.file_uploader(
            "Or Upload Voice Clip (WAV, MP3, M4A, WEBM, OGG)",
            type=["wav", "mp3", "m4a", "webm", "ogg"],
            key="bhashasetu_audio_upload",
        )
        if aud_file is not None:
            audio_bytes = aud_file.read()
            audio_name = aud_file.name

    if "bhashasetu_text" not in st.session_state:
        st.session_state["bhashasetu_text"] = lang_meta["sample"]

    if st.button("Load Sample Complaint in Selected Language"):
        st.session_state["bhashasetu_text"] = lang_meta["sample"]

    engine = VoiceToActionComplaintEngine()
    if audio_bytes and st.button("Transcribe Audio with Sarvam Saaras v4", use_container_width=True):
        prev = engine.preview_complaint(
            audio_bytes=audio_bytes,
            audio_filename=audio_name,
            language_code=sel_lang,
            stt_mode=stt_mode,
        )
        if prev.get("ready"):
            st.session_state["bhashasetu_text"] = prev["understanding"]["original_text"]
            st.success(f"Transcribed ({prev['stt_result'].get('provider_mode')}): {st.session_state['bhashasetu_text']}")
        else:
            st.warning(prev.get("error", "Transcription unavailable; please enter text below."))

    complaint_text = st.text_area(
        "Complaint Description (Speak or Type in Hindi, Hinglish, English, Bengali, Tamil, Telugu, Marathi, etc.)",
        key="bhashasetu_text",
        height=100,
    )

    # AI Preview before final submission
    preview = engine.preview_complaint(text=complaint_text, language_code=sel_lang) if complaint_text.strip() else None
    if preview and preview.get("ready"):
        und = preview["understanding"]
        with st.expander("AI Understanding & Translation Preview (Sarvam 105B / NLP)", expanded=True):
            p1, p2, p3 = st.columns(3)
            p1.metric("Detected Language", und["detected_language"])
            p2.metric("Detected Category", und["primary_category"])
            p3.metric("Estimated Severity", und["estimated_severity"])
            st.write(f"**English Translation / Summary:** {und['english_summary']}")
            if und["missing_information_prompts"]:
                st.caption("Suggested additions: " + ", ".join(und["missing_information_prompts"]))

    segments = road_service.list_road_segments_enriched()
    seg_map = {s["segment_id"]: s for s in segments}

    with st.form("bhashasetu_submit_form"):
        f1, f2 = st.columns(2)
        with f1:
            sel_seg = st.selectbox(
                "Nearest Road Corridor (Optional)",
                ["None"] + list(seg_map.keys()),
                format_func=lambda k: "Select later / Custom Location" if k == "None" else f"{k} — {seg_map[k]['name']} ({seg_map[k]['district']})",
            )
            default_cat = preview["understanding"]["primary_category"] if preview and preview.get("ready") else COMPLAINT_CATEGORIES[0]
            cat_idx = COMPLAINT_CATEGORIES.index(default_cat) if default_cat in COMPLAINT_CATEGORIES else 0
            category = st.selectbox("Confirm Complaint Category", COMPLAINT_CATEGORIES, index=cat_idx)
            severity = st.selectbox("Severity", ["Low", "Medium", "High"], index=1)
        with f2:
            state_val = st.text_input("State", value=seg_map[sel_seg]["state"] if sel_seg in seg_map else "Karnataka")
            dist_val = st.text_input("District", value=seg_map[sel_seg]["district"] if sel_seg in seg_map else "Hassan")
            city_val = st.text_input("City / Village", value=seg_map[sel_seg]["city"] if sel_seg in seg_map else "Rural Corridor")

        gps_consent = st.checkbox(strings["gps_consent"], value=False)
        lat_in, lon_in = None, None
        if gps_consent:
            g1, g2 = st.columns(2)
            def_lat = seg_map[sel_seg]["latitude"] if sel_seg in seg_map else 12.9716
            def_lon = seg_map[sel_seg]["longitude"] if sel_seg in seg_map else 77.5946
            lat_in = g1.number_input("Latitude", -90.0, 90.0, float(def_lat), format="%.5f")
            lon_in = g2.number_input("Longitude", -180.0, 180.0, float(def_lon), format="%.5f")

        photo = st.file_uploader("Attach Road Photo (Optional — EXIF stripped)", type=["jpg", "jpeg", "png", "webp"])
        submitted = st.form_submit_button(strings["submit_btn"], use_container_width=True)

    if submitted:
        try:
            user = st.session_state.get("auth_user")
            res = engine.register_complaint(
                original_text=complaint_text,
                language_code=sel_lang,
                category_override=category,
                severity_override=severity,
                segment_id=None if sel_seg == "None" else sel_seg,
                state=state_val,
                district=dist_val,
                city=city_val,
                latitude=lat_in,
                longitude=lon_in,
                location_consent=gps_consent,
                photo_bytes=photo.read() if photo else None,
                photo_filename=photo.name if photo else "road.jpg",
                speaker=speaker,
                user_id=user["id"] if user else None,
                generate_voice_confirmation=True,
            )
            cmp = res["complaint"]
            st.success(
                f"Complaint Registered: **{cmp['complaint_code']}** | Category: `{cmp['category']}` | "
                f"Status: **`{cmp['status']}`** (Awaiting human authority verification)."
            )
            if res.get("duplicate_warning"):
                st.warning(res["duplicate_warning"])

            tts = res.get("tts_confirmation")
            if tts:
                st.info(f"**Localized Confirmation ({tts.get('provider_mode')}):** {tts.get('text')}")
                play_base64_audio(tts.get("audio_base64"))
        except Exception as exc:
            st.error(f"Could not register complaint: {exc}")

    render_disclaimer(
        "Verification & Privacy Guarantee: Citizen complaints enter as `Submitted` and are NEVER automatically treated as verified hazards. "
        "GPS coordinates are saved only with explicit consent, and raw voice audio is discarded immediately after transcription."
    )
