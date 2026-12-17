"""Page 6: Predictive Risk Analytics & Explainable AI (XAI)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    plot_feature_contributions,
    render_disclaimer,
    risk_badge_html,
)
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor


def render() -> None:
    st.markdown("## Predictive Risk Analytics & Explainable AI")
    st.caption(
        "Hybrid Rule-Based + Calibrated Supervised ML risk prediction answering: WHY is this road considered risky?"
    )

    with st.form("risk_prediction_v2_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            road_category = st.selectbox(
                "Road Category", ["National Highway", "State Highway", "Major District Road", "Village Road"], index=1
            )
            surface_condition = st.selectbox("Surface Condition", ["Good", "Fair", "Poor", "Damaged"], index=2)
            lighting_status = st.selectbox("Lighting Status", ["Adequate", "Partial", "None"], index=2)
            signage_quality = st.selectbox("Signage Quality", ["Good", "Fair", "Inadequate", "Missing"], index=2)
        with c2:
            curvature_index = st.slider("Curvature Index", 0.0, 1.0, 0.74, 0.02)
            intersection_density = st.slider("Intersection Density (/km^2)", 0.0, 10.0, 2.8, 0.2)
            posted_speed_kmh = st.slider("Posted Speed Limit (km/h)", 20, 120, 70, 5)
            width_known = st.checkbox("Road width measurement available?", value=True)
            road_width_m = st.number_input("Road Width (m)", 3.0, 20.0, 6.2, 0.5) if width_known else None
        with c3:
            weather_condition = st.selectbox("Weather Condition", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3)
            rainfall_mm_hr = st.number_input("Rainfall (mm/hr)", 0.0, 100.0, 14.0, 0.5)
            vis_known = st.checkbox("Visibility reading available?", value=True)
            visibility_m = st.number_input("Visibility (m)", 50.0, 10000.0, 350.0, 50.0) if vis_known else None
            nearby_hazards_count = st.number_input("Nearby Reported Hazards", 0, 20, 2, 1)
            historical_incident_count = st.number_input("Prior Incident Records", 0, 50, 2, 1)

        submitted = st.form_submit_button("Predict & Explain Road Risk", use_container_width=True)

    if submitted:
        payload = {
            "road_category": road_category,
            "surface_condition": surface_condition,
            "road_width_m": road_width_m,
            "curvature_index": curvature_index,
            "intersection_density": intersection_density,
            "gradient_pct": 3.5,
            "lighting_status": lighting_status,
            "signage_quality": signage_quality,
            "rainfall_mm_hr": rainfall_mm_hr,
            "temperature_c": 24.0,
            "humidity_pct": 85.0 if "Rain" in weather_condition or weather_condition == "Fog" else 58.0,
            "wind_speed_kmh": 16.0,
            "visibility_m": visibility_m,
            "weather_condition": weather_condition,
            "posted_speed_kmh": posted_speed_kmh,
            "traffic_density_level": "Moderate",
            "nearby_hazards_count": nearby_hazards_count,
            "historical_incident_count": historical_incident_count,
        }
        res = road_service.run_risk_assessment(payload, persist=False)
        rb = res["rule_based"]
        ml = res["ml_supervised"]

        col_r, col_m = st.columns(2)
        with col_r:
            st.markdown(
                f"""
                <div class="rg-panel">
                    <h4>Rule-Based Heuristic Engine</h4>
                    {risk_badge_html(rb['risk_tier'])}
                    <p style="margin-top:0.6rem;"><strong>Heuristic Index:</strong> {rb['assessment_score']} / 100<br/>
                    <strong>Data Completeness:</strong> {rb['data_completeness_pct']}% | <strong>Confidence:</strong> {rb['confidence_score']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_m:
            if ml.get("available"):
                probs = ml["class_probabilities"]
                st.markdown(
                    f"""
                    <div class="rg-panel">
                        <h4>Calibrated ML Model ({ml['selected_model']})</h4>
                        {risk_badge_html(ml['predicted_risk_tier'])}
                        <p style="margin-top:0.6rem;">
                        <strong>Probabilities:</strong> Low {probs.get('Low', 0):.2f} | Med {probs.get('Medium', 0):.2f} | High {probs.get('High', 0):.2f}<br/>
                        <strong>Uncertainty:</strong> {ml['prediction_uncertainty']} | <strong>Version:</strong> {ml['model_version']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if ml.get("available"):
            st.info(f"**WHY is this road considered risky?** {ml['explanation']['why_risky_summary']}")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_feature_contributions(rb["contributing_factors"], "Rule-Based Domain Breakdown"),
                use_container_width=True,
            )
        with c2:
            if ml.get("available"):
                st.plotly_chart(
                    plot_feature_contributions(ml["explanation"]["contributions"], f"Local XAI ({ml['explanation']['method']})"),
                    use_container_width=True,
                )

        if ml.get("available") and ml["explanation"].get("baseline_comparison"):
            st.markdown("### Risk Factor Comparison vs Safe Highway Baseline")
            st.dataframe(pd.DataFrame(ml["explanation"]["baseline_comparison"]), use_container_width=True, hide_index=True)

        if rb["missing_factors"]:
            st.warning(f"Missing Input Transparency: {', '.join(rb['missing_factors'])}")

    # Model benchmark & global importance section
    predictor = MLRiskPredictor()
    eval_data = predictor.get_evaluation_results()
    if eval_data and "models" in eval_data:
        with st.expander("Model Benchmark Comparison (Stratified CV, Spatial Group CV, ROC-AUC & PR-AUC)"):
            rows = []
            for name, info in eval_data["models"].items():
                tm = info["test_metrics"]
                rows.append(
                    {
                        "Model": name,
                        "Selected": "Yes" if name == eval_data.get("selected_model") else "",
                        "CV F1-Macro": f"{info['cv_f1_macro_mean']} +/- {info['cv_f1_macro_std']}",
                        "Spatial Group CV F1": info.get("spatial_cv_f1_macro_mean", "-"),
                        "Test F1-Macro": tm["f1_macro"],
                        "ROC-AUC": tm["roc_auc_ovr_macro"],
                        "PR-AUC": tm.get("pr_auc_macro"),
                        "Brier Score": tm.get("brier_score_macro"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    g_imp = RiskExplainer().get_global_feature_importance(top_k=10)
    if g_imp.get("available") and g_imp.get("permutation_importance"):
        with st.expander("Global Feature Importance (Hold-Out Permutation F1 Drop)"):
            perm_fmt = [{"label": i["label"], "impact": i["importance_mean"]} for i in g_imp["permutation_importance"]]
            st.plotly_chart(plot_feature_contributions(perm_fmt, "Global Permutation Importance"), use_container_width=True)

    render_disclaimer(
        "Scientific Integrity: Supervised ML metrics reflect clearly labelled synthetic development benchmarks "
        "until calibrated against verified segment-level crash logs."
    )
