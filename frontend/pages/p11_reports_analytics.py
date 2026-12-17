"""Page 11: Reports, Analytics, Architecture & Scientific Limitations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer
from integrations.external_data import MORTH_REFERENCE_CONTEXT
from ml.inference.predictor import MLRiskPredictor


def render() -> None:
    st.markdown("## Reports, Analytics & System Methodology")
    st.caption(
        "Download authority inspection briefings (CSV, JSON, Markdown) and inspect dataset provenance, ML validation, and limitations."
    )

    st.markdown("### Downloadable Authority Reports")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download Priority Queue (CSV)",
            data=road_service.export_reports_bundle("csv"),
            file_name="roadguard_priority_queue.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download Executive Briefing (Markdown)",
            data=road_service.export_reports_bundle("markdown"),
            file_name="roadguard_executive_briefing.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Download Full Audit Bundle (JSON)",
            data=road_service.export_reports_bundle("json"),
            file_name="roadguard_audit_bundle.json",
            mime="application/json",
            use_container_width=True,
        )

    predictor = MLRiskPredictor()
    eval_data = predictor.get_evaluation_results()
    meta = predictor.get_metadata()

    if eval_data and "models" in eval_data:
        st.markdown("### Risk Model Evaluation Matrix (Hold-Out Test + Stratified & Spatial Group CV)")
        rows = []
        for name, info in eval_data["models"].items():
            tm = info["test_metrics"]
            rows.append(
                {
                    "Algorithm": name,
                    "Selected": "Yes" if name == eval_data.get("selected_model") else "",
                    "Stratified CV F1": f"{info['cv_f1_macro_mean']} +/- {info['cv_f1_macro_std']}",
                    "Spatial Group CV F1": info.get("spatial_cv_f1_macro_mean", "-"),
                    "Test Accuracy": tm["accuracy"],
                    "Test F1-Macro": tm["f1_macro"],
                    "ROC-AUC": tm["roc_auc_ovr_macro"],
                    "PR-AUC": tm.get("pr_auc_macro"),
                    "Brier": tm.get("brier_score_macro"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        sel = eval_data.get("selected_model")
        if sel in eval_data["models"]:
            cm = eval_data["models"][sel]["test_metrics"]["confusion_matrix"]
            labels = eval_data["models"][sel]["test_metrics"]["labels"]
            fig = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Hold-Out Test Confusion Matrix — {sel}",
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=330)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Dataset Provenance & Scientific Boundaries")
    st.write(f"**MoRTH Reference Context:** {MORTH_REFERENCE_CONTEXT['statistical_caveat']}")
    for obs in MORTH_REFERENCE_CONTEXT["key_observations"]:
        st.write(f"- {obs}")

    if meta:
        st.info(f"**Active Risk ML Disclaimer:** {meta.get('scientific_disclaimer')}")

    render_disclaimer(
        "ROADGUARD AI 2.0 is built for Road Safety Hackathon 2027 (Theme: Safer Speeds on Rural Roads and Highways). "
        "It is an explainable preventive decision-support platform, not an autonomous enforcement or certified crash-forecasting system."
    )
