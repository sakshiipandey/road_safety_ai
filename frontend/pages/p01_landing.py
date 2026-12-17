"""Page 1: Landing Page — ROADGUARD AI (Version 1.0)."""

from __future__ import annotations

import streamlit as st

from config import settings
from frontend.components.ui_components import render_disclaimer, render_kpi_card


def render(navigate_to) -> None:
    st.markdown(
        f"""
        <div class="rg-hero">
            <span class="rg-badge">{settings.COMPETITION} • Version {settings.APP_VERSION}</span>
            <h1>{settings.APP_NAME} — {settings.TAGLINE}</h1>
            <p><strong>{settings.APP_FULL_NAME}</strong><br/>
            Theme: <em>{settings.THEME}</em>. Built as an explainable, geospatial, preventive
            road-infrastructure safety decision-support system.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Intelligence Engines", "6", "Hybrid Risk, Geo Twin, CV, XAI, What-If, Priority")
    with c2:
        render_kpi_card("Speed Safety", "Context-Aware", "Weather, Curvature & Surface Margin")
    with c3:
        render_kpi_card("Explainability", "SHAP + Rules", "Factor Attribution & Missingness Tracking")
    with c4:
        render_kpi_card("System Posture", "Decision Support", "Transparent & Non-Autonomous")

    col_a, col_b = st.columns([1.2, 1.0])
    with col_a:
        st.markdown(
            """
            <div class="rg-panel">
                <h3>The Rural & Highway Safety Challenge</h3>
                <p>Rural roads and regional highways experience severe risk from over-speeding relative to
                geometry, sharp unlit curves, missing chevron signage, monsoon waterlogging, and degraded
                pavement surfaces. Conventional workflows react after crashes occur rather than proactively
                diagnosing infrastructure and environmental vulnerability.</p>
                <h4>How ROADGUARD AI (v1.0) Solves This</h4>
                <ul>
                    <li><strong>Predict:</strong> Combines transparent multi-factor heuristics with a benchmarked supervised ML pipeline.</li>
                    <li><strong>Explain:</strong> Surfaces exact contributing factors, data completeness %, and limitations.</li>
                    <li><strong>Prioritize:</strong> Ranks road corridors for engineering inspection using multi-criteria evidence.</li>
                    <li><strong>Prevent:</strong> Simulates hypothetical interventions and issues context-aware speed advisories.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            """
            <div class="rg-panel">
                <h3>Six Interconnected Intelligence Engines</h3>
                <ol>
                    <li><strong>Multi-Factor Risk Engine:</strong> Hybrid rule-based &amp; ML scoring.</li>
                    <li><strong>Geospatial Road Digital Twin:</strong> OSM geometry, curvature &amp; weather fusion.</li>
                    <li><strong>Computer Vision Lab:</strong> Privacy-safe EXIF-stripped image triage.</li>
                    <li><strong>Explainable AI Layer:</strong> SHAP / sensitivity attribution &amp; auditability.</li>
                    <li><strong>Intervention Simulator:</strong> Hypothetical before/after engineering scenarios.</li>
                    <li><strong>Action Prioritization:</strong> Evidence-backed authority inspection queue.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Quick Launch Modules")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Open Intelligence Dashboard", use_container_width=True):
        navigate_to("Intelligence Dashboard")
    if b2.button("Launch Geospatial Digital Twin", use_container_width=True):
        navigate_to("Geospatial Digital Twin")
    if b3.button("Run AI Risk & XAI Prediction", use_container_width=True):
        navigate_to("AI Risk Prediction")
    if b4.button("Simulate Safety Interventions", use_container_width=True):
        navigate_to("Intervention Simulator")

    render_disclaimer(
        "Scientific Integrity Notice: ROADGUARD AI (v1.0) is a preventive decision-support prototype, "
        "not an autonomous traffic enforcement tool or statistically calibrated crash-probability oracle."
    )
