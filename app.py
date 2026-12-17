"""
ROADGUARD AI 3.0 — India's First Multilingual Preventive Road Safety Command Center.
"""

from __future__ import annotations

import streamlit as st

from config import settings
from database.init_db import init_database
from frontend.components.ui_components import inject_theme, render_sidebar_auth
from frontend.pages import (
    p01_executive_overview,
    p02_indian_road_map,
    p03_risk_prediction_lab,
    p04_hazard_detection_lab,
    p05_bhashasetu_complaints,
    p06_saferoute,
    p07_ai_copilot,
    p08_weather_intelligence,
    p09_intervention_simulator,
    p10_priority_center,
    p11_complaint_tracking,
    p12_reports_analytics,
    p13_user_management,
)
from intelligence.multilingual import SUPPORTED_LANGUAGES

st.set_page_config(
    page_title=f"{settings.APP_NAME} — Multilingual Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Executive Dashboard",
    "Indian Road Safety Map",
    "Risk Prediction Lab",
    "AI Road Vision",
    "Multilingual Complaint Center",
    "SafeRoute AI",
    "AI Authority Copilot",
    "Weather Intelligence",
    "Intervention Simulator",
    "Inspection Priority Center",
    "Complaint Tracking",
    "Analytics and Reports",
    "User Management",
]


def _ensure_bootstrapped() -> None:
    if not st.session_state.get("_db_initialized"):
        init_database()
        st.session_state["_db_initialized"] = True


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name
    st.rerun()


def main() -> None:
    _ensure_bootstrapped()

    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "Dark Command"
    if "ui_lang" not in st.session_state:
        st.session_state["ui_lang"] = "en-IN"
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = PAGES[0]

    st.sidebar.markdown(
        f"""
        <div style="padding:0.35rem 0 0.65rem 0;">
            <div style="font-size:1.25rem;font-weight:800;color:#00D4FF;letter-spacing:0.03em;">
                {settings.APP_NAME}
            </div>
            <div style="font-size:0.75rem;color:#94A3B8;">
                v{settings.APP_VERSION} • Sarvam AI Powered
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ui_lang_keys = ["en-IN", "hi-IN", "hinglish", "bn-IN", "ta-IN", "te-IN", "mr-IN", "kn-IN"]
    st.sidebar.selectbox(
        "Interface Language / भाषा",
        ui_lang_keys,
        key="ui_lang",
        format_func=lambda k: f"{SUPPORTED_LANGUAGES[k]['native_name']} ({SUPPORTED_LANGUAGES[k]['name']})",
    )
    st.sidebar.radio(
        "Theme",
        ["Dark Command", "Light Civic"],
        key="ui_theme",
        horizontal=True,
    )

    inject_theme(st.session_state["ui_theme"])

    selected_page = st.sidebar.radio(
        "Command Center Navigation",
        PAGES,
        key="nav_page",
    )

    render_sidebar_auth()

    if selected_page == "Executive Dashboard":
        p01_executive_overview.render(_navigate_to)
    elif selected_page == "Indian Road Safety Map":
        p02_indian_road_map.render()
    elif selected_page == "Risk Prediction Lab":
        p03_risk_prediction_lab.render()
    elif selected_page == "AI Road Vision":
        p04_hazard_detection_lab.render()
    elif selected_page == "Multilingual Complaint Center":
        p05_bhashasetu_complaints.render()
    elif selected_page == "SafeRoute AI":
        p06_saferoute.render()
    elif selected_page == "AI Authority Copilot":
        p07_ai_copilot.render()
    elif selected_page == "Weather Intelligence":
        p08_weather_intelligence.render()
    elif selected_page == "Intervention Simulator":
        p09_intervention_simulator.render()
    elif selected_page == "Inspection Priority Center":
        p10_priority_center.render()
    elif selected_page == "Complaint Tracking":
        p11_complaint_tracking.render()
    elif selected_page == "Analytics and Reports":
        p12_reports_analytics.render()
    elif selected_page == "User Management":
        p13_user_management.render()


if __name__ == "__main__":
    main()
