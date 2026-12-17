"""Page 12: Analytics, Reports & Sarvam AI Telemetry."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import plotly_template, render_disclaimer
from integrations.external_data import MORTH_REFERENCE_CONTEXT
from integrations.sarvam_ai import SarvamClient
from ml.inference.predictor import MLRiskPredictor
from ml.inference.severity_predictor import SeverityPredictor


def render() -> None:
    st.markdown("## Analytics, Downloadable Reports & Model Evaluation")
    st.caption(
        "Export CSV/Markdown/JSON inspection briefings, review Sarvam AI status, and audit Risk & Severity ML metrics."
    )

    st.markdown("### Download Authority Briefings")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Priority Queue (CSV)",
        data=road_service.export_reports_bundle("csv"),
        file_name="roadguard_priority_queue.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Executive Briefing (Markdown)",
        data=road_service.export_reports_bundle("markdown"),
        file_name="roadguard_executive_briefing.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d3.download_button(
        "Full Audit Bundle (JSON)",
        data=road_service.export_reports_bundle("json"),
        file_name="roadguard_audit_bundle.json",
        mime="application/json",
        use_container_width=True,
    )

    complaints = road_service.list_complaints()
    if complaints:
        df_cmp = pd.DataFrame(complaints)
        c1, c2 = st.columns(2)
        with c1:
            fig_lang = px.bar(
                df_cmp["language_code"].value_counts().reset_index(),
                x="language_code",
                y="count",
                title="Citizen Complaints by Language",
                color_discrete_sequence=["#00D4FF"],
            )
            fig_lang.update_layout(template=plotly_template(), paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig_lang, use_container_width=True)
        with c2:
            fig_st = px.bar(
                df_cmp["status"].value_counts().reset_index(),
                x="status",
                y="count",
                title="Complaint Lifecycle Status Breakdown",
                color_discrete_sequence=["#3B82F6"],
            )
            fig_st.update_layout(template=plotly_template(), paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig_st, use_container_width=True)

    eval_data = MLRiskPredictor().get_evaluation_results()
    if eval_data and "models" in eval_data:
        st.markdown("### Road Risk ML Benchmark (Synthetic Benchmark — Not Real Crash Probabilities)")
        rows = [
            {
                "Algorithm": name,
                "Selected": "Yes" if name == eval_data.get("selected_model") else "",
                "CV F1-Macro": f"{info['cv_f1_macro_mean']} +/- {info['cv_f1_macro_std']}",
                "Spatial Group CV F1": info.get("spatial_cv_f1_macro_mean", "-"),
                "Test F1-Macro": info["test_metrics"]["f1_macro"],
                "ROC-AUC": info["test_metrics"]["roc_auc_ovr_macro"],
                "PR-AUC": info["test_metrics"].get("pr_auc_macro"),
            }
            for name, info in eval_data["models"].items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    sev_eval = SeverityPredictor().get_evaluation()
    if sev_eval and "models" in sev_eval:
        st.markdown("### Accident Severity ML Benchmark (Separate Conditional Severity Model)")
        s_rows = [
            {
                "Algorithm": name,
                "Selected": "Yes" if name == sev_eval.get("selected_model") else "",
                "CV F1-Macro": info["cv_f1_macro_mean"],
                "Test F1-Macro": info["test_metrics"]["f1_macro"],
                "ROC-AUC": info["test_metrics"]["roc_auc_ovr_macro"],
                "PR-AUC": info["test_metrics"].get("pr_auc_macro"),
            }
            for name, info in sev_eval["models"].items()
        ]
        st.dataframe(pd.DataFrame(s_rows), use_container_width=True, hide_index=True)

    with st.expander("Sarvam AI Service Status & Usage Monitoring"):
        st.json(SarvamClient().get_usage_stats())

    st.write(f"**MoRTH Reference Context:** {MORTH_REFERENCE_CONTEXT['statistical_caveat']}")
    render_disclaimer(
        "ROADGUARD AI 3.0 — Road Safety Hackathon 2027. All synthetic benchmarks and demonstration statistics are explicitly labelled."
    )
