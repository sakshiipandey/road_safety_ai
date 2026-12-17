"""
ROADGUARD AI (Version 1.0) — Main Streamlit Command Center Entrypoint.
"""

from __future__ import annotations

import streamlit as st

from config import settings
from database.init_db import init_database
from frontend.components.ui_components import inject_theme, render_sidebar_auth
from frontend.pages import (
    p01_landing,
    p02_dashboard,
    p03_risk_prediction,
    p04_geospatial_twin,
    p05_cv_lab,
    p06_speed_advisory,
    p07_intervention_simulator,
    p08_hazard_reporting,
    p09_authority_center,
    p10_methodology,
)

st.set_page_config(
    page_title=f"{settings.APP_NAME} v{settings.APP_VERSION} — Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Landing Page",
    "Intelligence Dashboard",
    "AI Risk Prediction",
    "Geospatial Digital Twin",
    "Computer Vision Lab",
    "Intelligent Speed Advisory",
    "Intervention Simulator",
    "Road Hazard Reporting",
    "Authority Intelligence Center",
    "Project and Methodology",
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

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]

    st.sidebar.markdown(
        f"""
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.25rem;font-weight:800;color:#00D4FF;letter-spacing:0.03em;">
                {settings.APP_NAME}
            </div>
            <div style="font-size:0.78rem;color:#94A3B8;">
                Version {settings.APP_VERSION} • {settings.TAGLINE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.sidebar.radio(
        "Command Navigation",
        PAGES,
        key="nav_page",
    )

    render_sidebar_auth()

    if selected_page == "Landing Page":
        p01_landing.render(_navigate_to)
    elif selected_page == "Intelligence Dashboard":
        p02_dashboard.render()
    elif selected_page == "AI Risk Prediction":
        p03_risk_prediction.render()
    elif selected_page == "Geospatial Digital Twin":
        p04_geospatial_twin.render()
    elif selected_page == "Computer Vision Lab":
        p05_cv_lab.render()
    elif selected_page == "Intelligent Speed Advisory":
        p06_speed_advisory.render()
    elif selected_page == "Intervention Simulator":
        p07_intervention_simulator.render()
    elif selected_page == "Road Hazard Reporting":
        p08_hazard_reporting.render()
    elif selected_page == "Authority Intelligence Center":
        p09_authority_center.render()
    elif selected_page == "Project and Methodology":
        p10_methodology.render()


if __name__ == "__main__":
    main()
