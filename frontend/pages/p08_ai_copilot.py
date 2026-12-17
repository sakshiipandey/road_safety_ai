"""Page 8: AI Road Safety Copilot (Grounded RAG Assistant)."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer


SAMPLE_PROMPTS = [
    "Show the 10 most critical road segments.",
    "Why is RG-NH48-001 classified as high risk?",
    "Which road requires immediate maintenance?",
    "Compare the risk before and after installing streetlights on RG-NH48-001.",
    "What intervention should be prioritized?",
]


def render() -> None:
    st.markdown("## AI Road Safety Copilot (RAG)")
    st.caption(
        "Ask questions grounded directly in live road segments, hazard reports, inspection tasks, XAI explanations, and intervention simulations."
    )

    if "copilot_history" not in st.session_state:
        st.session_state["copilot_history"] = []

    st.markdown("#### Quick Authority Prompts")
    p_cols = st.columns(len(SAMPLE_PROMPTS))
    for idx, prompt in enumerate(SAMPLE_PROMPTS):
        if p_cols[idx].button(prompt[:34] + ("..." if len(prompt) > 34 else ""), key=f"cp_btn_{idx}", use_container_width=True):
            ans = road_service.query_safety_copilot(prompt)
            st.session_state["copilot_history"].append(ans)

    with st.form("copilot_input_form"):
        user_q = st.text_input(
            "Ask the Road Safety Copilot",
            placeholder="e.g., Why is RG-NH75-007 high risk, or compare risk before and after streetlights?",
        )
        ask = st.form_submit_button("Query Live Intelligence RAG", use_container_width=True)

    if ask and user_q.strip():
        ans = road_service.query_safety_copilot(user_q.strip())
        st.session_state["copilot_history"].append(ans)

    for turn in reversed(st.session_state["copilot_history"][-6:]):
        st.markdown(
            f"""
            <div class="rg-panel">
                <div style="font-size:0.82rem;color:#38BDF8;font-weight:700;">QUERY • {turn['mode']}</div>
                <p style="font-size:1.05rem;font-weight:700;margin:0.25rem 0 0.6rem 0;">{turn['query']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(turn["answer_summary"])
        st.caption(f"**Sources Cited:** {', '.join(f'`{s}`' for s in turn['sources'])}")
        with st.expander("Inspect Retrieved Source Records"):
            st.dataframe(turn["retrieved_context"], use_container_width=True, hide_index=True)

    render_disclaimer(
        "Grounded RAG Policy: The Copilot retrieves actual application database records and never invents statistics. "
        "Evidence is separated from engineering recommendations."
    )
