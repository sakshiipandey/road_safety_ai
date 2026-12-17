"""
ROADGUARD AI (Version 1.0) — Reusable Command-Center UI Components & Plotly Charts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.services import road_service
from config import settings


def inject_theme() -> None:
    css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def render_kpi_card(label: str, value: Any, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="rg-kpi-card">
            <div class="rg-kpi-label">{label}</div>
            <div class="rg-kpi-value">{value}</div>
            <div class="rg-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(tier: str) -> str:
    cls = {
        "High": "rg-pill-high",
        "Medium": "rg-pill-medium",
        "Low": "rg-pill-low",
    }.get(tier, "rg-pill-medium")
    return f'<span class="rg-pill {cls}">{tier} Risk</span>'


def render_disclaimer(text: str) -> None:
    st.markdown(f'<div class="rg-disclaimer">{text}</div>', unsafe_allow_html=True)


def render_sidebar_auth() -> None:
    """Role-aware authentication panel in the sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Access & Role Session")
    user = st.session_state.get("auth_user")

    if user:
        st.sidebar.success(
            f"Signed in: **{user['full_name']}** (`{user['role'].upper()}`)"
        )
        if st.sidebar.button("Sign Out", use_container_width=True):
            st.session_state.pop("auth_user", None)
            st.rerun()
        return

    with st.sidebar.expander("Sign In (Public / Analyst / Admin)", expanded=False):
        username = st.text_input("Username or Email", key="login_user")
        password = st.text_input("Password", type="password", key="login_pwd")
        if st.button("Sign In", use_container_width=True, key="login_btn"):
            auth = road_service.authenticate_user(username.strip(), password)
            if auth:
                st.session_state["auth_user"] = auth
                st.rerun()
            else:
                st.error("Invalid credentials.")

        st.caption(
            "Hackathon demo accounts:\n"
            "- `admin` / `Admin@RoadGuard1!`\n"
            "- `analyst` / `Analyst@RoadGuard1!`\n"
            "- `citizen` / `Citizen@RoadGuard1!`"
        )


def plot_risk_distribution(segments: List[Dict[str, Any]]) -> go.Figure:
    counts = {"Low": 0, "Medium": 0, "High": 0}
    for s in segments:
        t = s.get("risk_tier", "Medium")
        counts[t] = counts.get(t, 0) + 1

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(counts.keys()),
                y=list(counts.values()),
                marker_color=["#10B981", "#F59E0B", "#EF4444"],
                text=list(counts.values()),
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Segment Risk Distribution",
        xaxis_title="Risk Tier",
        yaxis_title="Road Segments",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,31,56,0.55)",
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
    )
    return fig


def plot_hazard_categories(hazards: List[Dict[str, Any]]) -> go.Figure:
    if not hazards:
        fig = go.Figure()
        fig.update_layout(title="No hazard reports recorded yet", template="plotly_dark", height=320)
        return fig

    df = pd.DataFrame(hazards)
    counts = df["hazard_type"].value_counts().reset_index()
    counts.columns = ["Hazard Type", "Count"]
    fig = px.pie(
        counts,
        names="Hazard Type",
        values="Count",
        hole=0.45,
        color_discrete_sequence=["#00D4FF", "#3B82F6", "#F59E0B", "#EF4444", "#10B981"],
    )
    fig.update_layout(
        title="Reported Hazard Categories",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin={"l": 15, "r": 15, "t": 45, "b": 15},
    )
    return fig


def plot_data_completeness(segments: List[Dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(
        [
            {
                "Segment": s["segment_id"],
                "Completeness (%)": s.get("data_completeness_pct", 0.0),
                "Risk Score": s.get("risk_score", 0.0),
            }
            for s in segments
        ]
    )
    fig = px.bar(
        df,
        x="Segment",
        y="Completeness (%)",
        color="Risk Score",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
    )
    fig.update_layout(
        title="Segment Data Completeness & Risk Overlay",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,31,56,0.55)",
        height=320,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
    )
    return fig


def plot_feature_contributions(contributions: List[Dict[str, Any]], title: str) -> go.Figure:
    if not contributions:
        return go.Figure()
    df = pd.DataFrame(contributions)
    if "points" in df.columns:
        df = df.sort_values("points", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=df["points"],
                y=df["factor"],
                orientation="h",
                marker_color="#00D4FF",
                text=df["points"],
                textposition="auto",
            )
        )
        fig.update_layout(xaxis_title="Risk Index Contribution (pts)")
    else:
        df = df.sort_values("impact", ascending=True)
        colors = ["#EF4444" if v > 0 else "#10B981" for v in df["impact"]]
        fig = go.Figure(
            go.Bar(
                x=df["impact"],
                y=df["label"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig.update_layout(xaxis_title="Impact on High-Risk Probability")

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,31,56,0.55)",
        height=360,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
    )
    return fig


def plot_intervention_comparison(
    before_score: float,
    after_score: float,
    changed_factors: List[Dict[str, Any]],
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                name="Baseline",
                x=["Overall Risk Index"],
                y=[before_score],
                marker_color="#EF4444",
                text=[before_score],
                textposition="auto",
            ),
            go.Bar(
                name="Simulated Post-Intervention",
                x=["Overall Risk Index"],
                y=[after_score],
                marker_color="#10B981",
                text=[after_score],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(
        title="Hypothetical Before vs After Risk Index",
        yaxis_range=[0, 100],
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,31,56,0.55)",
        height=320,
    )
    return fig
