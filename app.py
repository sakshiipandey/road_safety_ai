"""
ROADGUARD AI 2.0 — Main Streamlit Smart Government Command Center Entrypoint.
"""

from __future__ import annotations

import streamlit as st

from config import settings
from database.init_db import init_database
from frontend.components.ui_components import inject_theme, render_sidebar_auth
from frontend.pages import (
    p01_executive_overview,
    p02_live_intelligence,
    p03_hotspot_map,
    p04_hazard_detection_lab,
    p05_saferoute,
    p06_predictive_risk,
    p07_severity_analytics,
    p08_ai_copilot,
    p09_intervention_simulator,
    p10_authority_center,
    p11_reports_analytics,
)

st.set_page_config(
    page_title=f"{settings.APP_NAME} — Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Executive Overview",
    "Live Road Intelligence",
    "Accident Hotspot Map",
    "Road Hazard Detection Lab",
    "SafeRoute AI",
    "Predictive Risk Analytics",
    "Accident Severity Analytics",
    "AI Safety Copilot",
    "Intervention Simulator",
    "Authority Action Center",
    "Reports and Analytics",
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
    inject_theme()

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = PAGES[0]

    st.sidebar.markdown(
        f"""
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.25rem;font-weight:800;color:#00D4FF;letter-spacing:0.03em;">
                {settings.APP_NAME}
            </div>
            <div style="font-size:0.76rem;color:#94A3B8;">
                v{settings.APP_VERSION} • {settings.TAGLINE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.sidebar.radio(
        "Command Center Navigation",
        PAGES,
        key="nav_page",
    )

    render_sidebar_auth()

    if selected_page == "Executive Overview":
        p01_executive_overview.render(_navigate_to)
    elif selected_page == "Live Road Intelligence":
        p02_live_intelligence.render()
    elif selected_page == "Accident Hotspot Map":
        p03_hotspot_map.render()
    elif selected_page == "Road Hazard Detection Lab":
        p04_hazard_detection_lab.render()
    elif selected_page == "SafeRoute AI":
        p05_saferoute.render()
    elif selected_page == "Predictive Risk Analytics":
        p06_predictive_risk.render()
    elif selected_page == "Accident Severity Analytics":
        p07_severity_analytics.render()
    elif selected_page == "AI Safety Copilot":
        p08_ai_copilot.render()
    elif selected_page == "Intervention Simulator":
        p09_intervention_simulator.render()
    elif selected_page == "Authority Action Center":
        p10_authority_center.render()
    elif selected_page == "Reports and Analytics":
        p11_reports_analytics.render()


if __name__ == "__main__":
    main()
