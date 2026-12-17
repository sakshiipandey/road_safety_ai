"""Page 7: Accident Severity Analytics (Separate ML Severity Model)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import render_disclaimer, render_kpi_card, risk_badge_html
from ml.inference.severity_predictor import SeverityPredictor


def render() -> None:
    st.markdown("## Accident Severity Analytics")
    st.caption(
        "Conditional crash outcome severity (`Minor`, `Serious`, `Fatal`) — strictly separate from crash occurrence likelihood."
    )

    accidents = road_service.list_accident_records()
    if accidents:
        df_acc = pd.DataFrame(accidents)
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            counts = df_acc["severity"].value_counts().reset_index()
            counts.columns = ["Severity", "Count"]
            fig1 = px.pie(
                counts,
                names="Severity",
                values="Count",
                hole=0.45,
                title="Incident Records by Outcome Severity (Demo Dataset)",
                color="Severity",
                color_discrete_map={"Minor": "#10B981", "Serious": "#F59E0B", "Fatal": "#EF4444"},
            )
            fig1.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=310)
            st.plotly_chart(fig1, use_container_width=True)

        with c_chart2:
            fig2 = px.histogram(
                df_acc,
                x="weather_condition",
                color="severity",
                barmode="group",
                title="Severity Breakdown by Weather Context (Demo Dataset)",
                color_discrete_map={"Minor": "#10B981", "Serious": "#F59E0B", "Fatal": "#EF4444"},
            )
            fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=310)
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Estimate Conditional Crash Outcome Severity")
    with st.form("severity_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            road_cat = st.selectbox(
                "Road Category", ["National Highway", "State Highway", "Major District Road", "Village Road"], index=0
            )
            weather = st.selectbox("Weather Condition", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3)
            lighting = st.selectbox("Lighting Condition", ["Daylight", "Dawn/Dusk", "Dark - Lit", "Dark - Unlit"], index=3)
            surface = st.selectbox("Road Surface", ["Dry", "Wet", "Damaged", "Flooded"], index=1)
        with c2:
            posted_speed = st.slider("Posted Speed Limit (km/h)", 30, 120, 80, 5)
            vehicle_speed = st.slider("Estimated Impact / Vehicle Speed (km/h)", 20, 140, 95, 5)
            curvature = st.slider("Curvature Index", 0.0, 1.0, 0.65, 0.05)
            visibility = st.number_input("Visibility (m)", 50.0, 10000.0, 300.0, 50.0)
        with c3:
            vehicles = st.number_input("Vehicles Involved", 1, 10, 2, 1)
            heavy_veh = st.checkbox("Heavy Commercial Vehicle Involved", value=True)
            vru = st.checkbox("Pedestrian / Two-Wheeler Involved", value=False)
            junction = st.checkbox("Near Junction", value=True)
            ems_delay = st.slider("Emergency Response Delay (min)", 3, 60, 22, 1)

        submitted = st.form_submit_button("Predict Conditional Crash Severity", use_container_width=True)

    if submitted:
        res = road_service.run_severity_prediction(
            {
                "road_category": road_cat,
                "weather_condition": weather,
                "lighting_condition": lighting,
                "road_surface": surface,
                "posted_speed_kmh": posted_speed,
                "vehicle_speed_kmh": float(vehicle_speed),
                "curvature_index": curvature,
                "visibility_m": float(visibility),
                "vehicles_involved": int(vehicles),
                "heavy_vehicle_involved": int(heavy_veh),
                "vulnerable_road_user_involved": int(vru),
                "junction_proximity": int(junction),
                "emergency_response_delay_min": float(ems_delay),
            }
        )
        if not res.get("available"):
            st.warning(res.get("reason", "Severity model not trained yet."))
        else:
            probs = res["class_probabilities"]
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Predicted Severity", res["predicted_severity"], f"Model: {res['selected_model']}")
            with k2:
                render_kpi_card("Model Confidence", f"{int(res['confidence'] * 100)}%", f"Calibrated: {res['probability_calibrated']}")
            with k3:
                render_kpi_card("Fatal Probability", f"{probs.get('Fatal', 0):.2f}", f"Serious {probs.get('Serious', 0):.2f} | Minor {probs.get('Minor', 0):.2f}")

            st.markdown("#### Key Features Influencing Fatal/Serious Outcome Sensitivity")
            st.dataframe(pd.DataFrame(res["top_contributing_features"]), use_container_width=True, hide_index=True)

    sev_eval = SeverityPredictor().get_evaluation()
    if sev_eval and "models" in sev_eval:
        with st.expander("Severity Model Benchmark Evaluation (Synthetic Benchmark)"):
            rows = [
                {
                    "Algorithm": m,
                    "Selected": "Yes" if m == sev_eval.get("selected_model") else "",
                    "CV F1-Macro": info["cv_f1_macro_mean"],
                    "Test F1-Macro": info["test_metrics"]["f1_macro"],
                    "ROC-AUC": info["test_metrics"]["roc_auc_ovr_macro"],
                    "PR-AUC": info["test_metrics"].get("pr_auc_macro"),
                }
                for m, info in sev_eval["models"].items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    render_disclaimer(
        "Likelihood vs Severity Distinction: This model predicts conditional severity (Minor/Serious/Fatal) "
        "assuming an incident context. It does NOT estimate crash frequency and is trained on synthetic benchmark data."
    )
