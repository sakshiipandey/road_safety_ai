"""
ROADGUARD AI 3.0 — Reusable Command-Center UI Components, Theme Switcher & Plotly Charts.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.services import road_service


def inject_theme(theme_mode: str = "Dark Command") -> None:
    css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    if theme_mode == "Light Civic":
        mode_css = """
        .stApp { background: linear-gradient(180deg, #F1F5F9 0%, #E2E8F0 100%); color: #0F172A; }
        section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #CBD5E1; color: #0F172A; }
        .rg-hero { background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%); color: #F8FAFC; border: 1px solid #1D4ED8; }
        .rg-hero h1, .rg-hero p { color: #F8FAFC; }
        .rg-badge { background: rgba(56, 189, 248, 0.22); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.45); }
        .rg-kpi-card { background: #FFFFFF; border: 1px solid #CBD5E1; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06); }
        .rg-kpi-label { color: #475569; }
        .rg-kpi-value { color: #0F172A; }
        .rg-kpi-sub { color: #0284C7; }
        .rg-panel { background: #FFFFFF; border: 1px solid #CBD5E1; color: #0F172A; }
        .rg-disclaimer { background: #EFF6FF; color: #1E293B; border-left-color: #2563EB; }
        """
    else:
        mode_css = """
        .stApp { background: radial-gradient(circle at 12% 10%, #0F2347 0%, #060D1F 48%, #040914 100%); color: #F1F5F9; }
        section[data-testid="stSidebar"] { background: linear-gradient(180deg, #071024 0%, #0B1730 100%); border-right: 1px solid rgba(56,189,248,0.2); }
        .rg-hero { background: linear-gradient(135deg, rgba(17, 31, 56, 0.96) 0%, rgba(11, 21, 40, 0.96) 60%, rgba(0, 212, 255, 0.14) 100%); border: 1px solid rgba(0, 212, 255, 0.32); }
        .rg-hero h1 { color: #FFFFFF; }
        .rg-hero p { color: #CBD5E1; }
        .rg-badge { background: rgba(0, 212, 255, 0.14); color: #00D4FF; border: 1px solid rgba(0, 212, 255, 0.35); }
        .rg-kpi-card { background: linear-gradient(160deg, #111F38 0%, #0C172C 100%); border: 1px solid rgba(56,189,248,0.20); }
        .rg-kpi-label { color: #94A3B8; }
        .rg-kpi-value { color: #F8FAFC; }
        .rg-kpi-sub { color: #38BDF8; }
        .rg-panel { background: #0E1B33; border: 1px solid rgba(148, 163, 184, 0.22); color: #F1F5F9; }
        .rg-disclaimer { background: rgba(37, 99, 235, 0.12); color: #CBD5E1; }
        """
    st.markdown(f"<style>{base_css}\n{mode_css}</style>", unsafe_allow_html=True)


def plotly_template() -> str:
    return "plotly_white" if st.session_state.get("ui_theme") == "Light Civic" else "plotly_dark"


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
    cls = {"High": "rg-pill-high", "Medium": "rg-pill-medium", "Low": "rg-pill-low"}.get(tier, "rg-pill-medium")
    return f'<span class="rg-pill {cls}">{tier} Risk</span>'


def render_disclaimer(text: str) -> None:
    st.markdown(f'<div class="rg-disclaimer">{text}</div>', unsafe_allow_html=True)


def play_base64_audio(audio_b64: str | None) -> None:
    if audio_b64:
        try:
            st.audio(base64.b64decode(audio_b64), format="audio/wav")
        except Exception:
            pass


def render_sidebar_auth() -> None:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Access & Role Session")
    user = st.session_state.get("auth_user")

    if user:
        st.sidebar.success(f"Signed in: **{user['full_name']}** (`{user['role'].upper()}`)")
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
            "Demo accounts:\n"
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
        title="Monitored Road Risk Distribution",
        xaxis_title="Risk Tier",
        yaxis_title="Corridors",
        template=plotly_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        height=310,
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
    )
    return fig


def plot_hazard_categories(hazards: List[Dict[str, Any]]) -> go.Figure:
    if not hazards:
        fig = go.Figure()
        fig.update_layout(title="No hazard reports yet", template=plotly_template(), height=310)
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
        title="Reported Road Hazards",
        template=plotly_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        height=310,
        margin={"l": 15, "r": 15, "t": 45, "b": 15},
    )
    return fig


def plot_data_completeness(segments: List[Dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(
        [
            {
                "Segment": s["segment_id"],
                "State": s.get("state", "India"),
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
        hover_data=["State"],
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
    )
    fig.update_layout(
        title="Attribute Completeness & Risk Overlay Across Indian Corridors",
        template=plotly_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        height=310,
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
        fig = go.Figure(go.Bar(x=df["impact"], y=df["label"], orientation="h", marker_color=colors))
        fig.update_layout(xaxis_title="Shapley / Probability Impact")

    fig.update_layout(
        title=title,
        template=plotly_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        height=350,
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
            go.Bar(name="Existing", x=["Heuristic Risk Index"], y=[before_score], marker_color="#EF4444", text=[before_score], textposition="auto"),
            go.Bar(name="Simulated (Hypothetical)", x=["Heuristic Risk Index"], y=[after_score], marker_color="#10B981", text=[after_score], textposition="auto"),
        ]
    )
    fig.update_layout(
        title="Existing vs Hypothetical Post-Intervention Risk Index",
        yaxis_range=[0, 100],
        barmode="group",
        template=plotly_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        height=310,
    )
    return fig
