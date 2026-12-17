"""Page 10: Project Architecture, ML Benchmark & Scientific Limitations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.components.ui_components import plot_feature_contributions, render_disclaimer
from integrations.external_data import MORTH_REFERENCE_CONTEXT
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor


def render() -> None:
    st.markdown("## Project Architecture, Methodology & Limitations")
    st.caption("Complete transparency on ROADGUARD AI (Version 1.0) models, datasets, and scientific boundaries.")

    predictor = MLRiskPredictor()
    explainer = RiskExplainer()
    meta = predictor.get_metadata()
    eval_data = predictor.get_evaluation_results()

    st.markdown(
        """
        <div class="rg-panel">
            <h3>System Architecture (Version 1.0)</h3>
            <ul>
                <li><strong>Presentation Layer:</strong> Custom Streamlit Smart-City Command Center with Plotly &amp; PyDeck.</li>
                <li><strong>API &amp; Security Layer:</strong> FastAPI REST service, HS256 JWT authentication, bcrypt hashing, RBAC, rate limiting, EXIF-stripped uploads.</li>
                <li><strong>Persistence Layer:</strong> Relational SQLite database (8 normalized tables) with PostgreSQL-ready config.</li>
                <li><strong>Six Intelligence Engines:</strong> Hybrid Risk Engine, Geospatial Road Digital Twin, Computer Vision Visual Triage, XAI Transparency, What-If Intervention Simulator, and Action Prioritization.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if eval_data and "models" in eval_data:
        st.markdown("### Supervised ML Benchmark Comparison (Hold-Out Test & 5-Fold Stratified CV)")
        rows = []
        for name, info in eval_data["models"].items():
            tm = info["test_metrics"]
            rows.append(
                {
                    "Algorithm": name,
                    "Selected": "Yes" if name == eval_data.get("selected_model") else "",
                    "CV F1-Macro": f"{info['cv_f1_macro_mean']} +/- {info['cv_f1_macro_std']}",
                    "Test Accuracy": tm["accuracy"],
                    "Test Precision (Macro)": tm["precision_macro"],
                    "Test Recall (Macro)": tm["recall_macro"],
                    "Test F1-Macro": tm["f1_macro"],
                    "Test ROC-AUC (OVR)": tm["roc_auc_ovr_macro"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        selected = eval_data.get("selected_model")
        if selected and selected in eval_data["models"]:
            cm = eval_data["models"][selected]["test_metrics"]["confusion_matrix"]
            labels = eval_data["models"][selected]["test_metrics"]["labels"]
            fig_cm = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={"x": "Predicted Tier", "y": "Benchmark Label", "color": "Count"},
                title=f"Hold-Out Test Confusion Matrix — {selected}",
            )
            fig_cm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=340)
            st.plotly_chart(fig_cm, use_container_width=True)

    g_imp = explainer.get_global_feature_importance(top_k=10)
    if g_imp.get("available") and g_imp.get("permutation_importance"):
        perm_formatted = [
            {
                "label": item["label"],
                "impact": item["importance_mean"],
            }
            for item in g_imp["permutation_importance"]
        ]
        st.plotly_chart(
            plot_feature_contributions(perm_formatted, "Global Permutation Importance (F1-Macro Drop)"),
            use_container_width=True,
        )

    st.markdown("### Dataset Provenance & Limitations")
    st.write(f"**MoRTH Reference Context:** {MORTH_REFERENCE_CONTEXT['statistical_caveat']}")
    for obs in MORTH_REFERENCE_CONTEXT["key_observations"]:
        st.write(f"- {obs}")

    if meta:
        st.info(f"**Active ML Metadata Disclaimer:** {meta.get('scientific_disclaimer')}")

    render_disclaimer(
        "ROADGUARD AI (Version 1.0) is developed for Road Safety Hackathon 2027 (Theme: Safer Speeds on Rural Roads and Highways). "
        "It is a preventive engineering & advisory prototype, not a certified crash forecasting or enforcement system."
    )
