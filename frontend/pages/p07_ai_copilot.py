"""Page 7: AI Authority Copilot (Sarvam 105B + RAG + Voice STT/TTS)."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import play_base64_audio, render_disclaimer
from integrations.sarvam_ai import BULBUL_SPEAKERS
from intelligence.multilingual import MultilingualService

HINDI_ENGLISH_PROMPTS = [
    "मेरे जिले की सबसे खतरनाक सड़कें कौन सी हैं?",
    "Which roads need immediate inspection?",
    "इस सड़क का risk high क्यों है? (RG-NH48-001)",
    "कौन से road segments पर सबसे ज्यादा verified complaints हैं?",
    "Compare risk before and after installing streetlights on RG-NH48-001.",
]


def render() -> None:
    st.markdown("## AI Authority Copilot (Sarvam 105B + Grounded RAG)")
    st.caption(
        "Ask authority questions in Hindi, English, or Hinglish via text or voice. Answers retrieve live DB records with source citations."
    )

    if "copilot_v3_history" not in st.session_state:
        st.session_state["copilot_v3_history"] = []

    c1, c2, c3 = st.columns(3)
    resp_lang = c1.selectbox("Response Language", ["auto", "hi-IN", "en-IN", "bn-IN", "ta-IN", "te-IN", "mr-IN", "kn-IN"], index=0)
    speaker = c2.selectbox("Voice Speaker (Bulbul v4 Flash)", BULBUL_SPEAKERS, index=0)
    speak_out = c3.checkbox("Speak Answer via Bulbul TTS", value=False)

    # Optional Voice Input via Saaras v4
    try:
        from streamlit_mic_recorder import mic_recorder  # type: ignore

        mic = mic_recorder(start_prompt="Ask by Voice (Saaras v4)", stop_prompt="Stop", just_once=True, key="copilot_mic")
        if mic and mic.get("bytes"):
            stt = MultilingualService().transcribe_citizen_audio(mic["bytes"], "copilot_q.webm", lang_code=resp_lang)
            if stt.get("transcript"):
                ans = road_service.query_safety_copilot(
                    stt["transcript"], response_language=resp_lang, include_voice=speak_out, speaker=speaker
                )
                st.session_state["copilot_v3_history"].append(ans)
            else:
                st.warning(stt.get("message", "Live STT requires SARVAM_API_KEY; type your question below."))
    except Exception:
        pass

    st.markdown("#### Sample Multilingual Authority Queries")
    p_cols = st.columns(len(HINDI_ENGLISH_PROMPTS))
    for idx, prompt in enumerate(HINDI_ENGLISH_PROMPTS):
        if p_cols[idx].button(prompt[:30] + ("..." if len(prompt) > 30 else ""), key=f"cp3_btn_{idx}", use_container_width=True):
            ans = road_service.query_safety_copilot(
                prompt, response_language=resp_lang, include_voice=speak_out, speaker=speaker
            )
            st.session_state["copilot_v3_history"].append(ans)

    with st.form("copilot_v3_form"):
        q = st.text_input(
            "Ask Copilot (Hindi / English / Regional)",
            placeholder="e.g., मेरे जिले की सबसे खतरनाक सड़कें कौन सी हैं? or Which roads need immediate inspection?",
        )
        if st.form_submit_button("Ask Grounded Copilot", use_container_width=True) and q.strip():
            ans = road_service.query_safety_copilot(
                q.strip(), response_language=resp_lang, include_voice=speak_out, speaker=speaker
            )
            st.session_state["copilot_v3_history"].append(ans)

    for turn in reversed(st.session_state["copilot_v3_history"][-5:]):
        st.markdown(
            f"""
            <div class="rg-panel">
                <div style="font-size:0.80rem;color:#38BDF8;font-weight:700;">{turn['mode']} • Lang: {turn.get('detected_language')}</div>
                <p style="font-size:1.05rem;font-weight:700;margin:0.25rem 0 0.5rem 0;">{turn['query']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(turn["answer_summary"])
        if turn.get("tts_audio") and turn["tts_audio"].get("audio_base64"):
            play_base64_audio(turn["tts_audio"]["audio_base64"])
        st.caption(f"**Sources:** {', '.join(f'`{s}`' for s in turn['sources'])}")
        with st.expander("Retrieved Database Evidence"):
            st.dataframe(turn["retrieved_context"], use_container_width=True, hide_index=True)

    render_disclaimer(
        "Anti-Hallucination Policy: Copilot answers are strictly grounded in live SQLite records, XAI attributions, and simulator outputs. "
        "Verified facts are separated from recommendations."
    )
