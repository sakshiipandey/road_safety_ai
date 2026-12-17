"""Page 3: Risk Prediction Lab (Road Risk vs Likelihood vs Accident Severity + XAI)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    plot_feature_contributions,
    render_disclaimer,
    render_kpi_card,
    risk_badge_html,
)
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor


def render() -> None:
    st.markdown("## Indian Road Risk & Severity Prediction Lab")
    st.caption(
        "Strictly distinguishes: (1) Heuristic Road Condition Risk Index, (2) Synthetic-Benchmark Likelihood Tier, and (3) Conditional Crash Outcome Severity."
    )

    tab_risk, tab_sev = st.tabs(["Road Condition & Risk Prediction (XAI)", "Accident Severity Prediction"])

    with tab_risk:
        with st.form("risk_lab_v3_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                road_category = st.selectbox("Road Category", ["National Highway", "State Highway", "Major District Road", "Village Road"], index=1)
                surface_condition = st.selectbox("Surface Quality", ["Good", "Fair", "Poor", "Damaged"], index=2)
                lighting_status = st.selectbox("Lighting", ["Adequate", "Partial", "None"], index=2)
                signage_quality = st.selectbox("Signage", ["Good", "Fair", "Inadequate", "Missing"], index=2)
            with c2:
                curvature_index = st.slider("Curvature Index", 0.0, 1.0, 0.75, 0.02)
                intersection_density = st.slider("Junction Density (/km^2)", 0.0, 10.0, 2.8, 0.2)
                posted_speed_kmh = st.slider("Posted Speed Limit (km/h)", 20, 120, 70, 5)
                width_known = st.checkbox("Road width available?", value=True)
                road_width_m = st.number_input("Road Width (m)", 3.0, 20.0, 6.2, 0.5) if width_known else None
            with c3:
                weather_condition = st.selectbox("Weather", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3)
                rainfall_mm_hr = st.number_input("Rainfall (mm/hr)", 0.0, 100.0, 15.0, 0.5)
                vis_known = st.checkbox("Visibility reading available?", value=True)
                visibility_m = st.number_input("Visibility (m)", 50.0, 10000.0, 320.0, 50.0) if vis_known else None
                nearby_hazards_count = st.number_input("Verified Road Hazards Nearby", 0, 20, 3, 1)
                historical_incident_count = st.number_input("Prior Accident Records", 0, 50, 2, 1)

            submitted = st.form_submit_button("Assess Road Risk & Explain (SHAP / Rules)", use_container_width=True)

        if submitted:
            res = road_service.run_risk_assessment(
                {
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
                },
                persist=False,
            )
            rb, ml = res["rule_based"], res["ml_supervised"]

            col_r, col_m = st.columns(2)
            with col_r:
                st.markdown(
                    f"""
                    <div class="rg-panel">
                        <h4>Road Condition Heuristic Index</h4>
                        {risk_badge_html(rb['risk_tier'])}
                        <p style="margin-top:0.5rem;">Score: <strong>{rb['assessment_score']} / 100</strong> | Completeness: {rb['data_completeness_pct']}%</p>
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
                            <h4>ML Risk Tier ({ml['selected_model']})</h4>
                            {risk_badge_html(ml['predicted_risk_tier'])}
                            <p style="margin-top:0.5rem;">Low {probs.get('Low', 0):.2f} | Med {probs.get('Medium', 0):.2f} | High {probs.get('High', 0):.2f} (Synthetic Benchmark)</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            if ml.get("available"):
                st.info(f"**WHY is this road risky?** {ml['explanation']['why_risky_summary']}")

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_feature_contributions(rb["contributing_factors"], "Heuristic Factor Points"), use_container_width=True)
            with c2:
                if ml.get("available"):
                    st.plotly_chart(plot_feature_contributions(ml["explanation"]["contributions"], f"XAI ({ml['explanation']['method']})"), use_container_width=True)

            if ml.get("available") and ml["explanation"].get("baseline_comparison"):
                st.dataframe(pd.DataFrame(ml["explanation"]["baseline_comparison"]), use_container_width=True, hide_index=True)

    with tab_sev:
        with st.form("severity_v3_form"):
            s1, s2, s3 = st.columns(3)
            with s1:
                road_cat = st.selectbox("Road Category", ["National Highway", "State Highway", "Major District Road", "Village Road"], key="sev_rc")
                weather = st.selectbox("Weather", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3, key="sev_w")
                lighting = st.selectbox("Lighting Condition", ["Daylight", "Dawn/Dusk", "Dark - Lit", "Dark - Unlit"], index=3, key="sev_l")
                surface = st.selectbox("Road Surface", ["Dry", "Wet", "Damaged", "Flooded"], index=1, key="sev_s")
            with s2:
                posted_spd = st.slider("Posted Limit (km/h)", 30, 120, 80, 5, key="sev_ps")
                veh_spd = st.slider("Impact / Vehicle Speed (km/h)", 20, 140, 95, 5, key="sev_vs")
                curv = st.slider("Curvature", 0.0, 1.0, 0.65, 0.05, key="sev_c")
                vis = st.number_input("Visibility (m)", 50.0, 10000.0, 300.0, 50.0, key="sev_vis")
            with s3:
                vehs = st.number_input("Vehicles Involved", 1, 10, 2, 1, key="sev_n")
                hv = st.checkbox("Heavy Commercial Vehicle", value=True, key="sev_hv")
                vru = st.checkbox("Pedestrian / Two-Wheeler", value=False, key="sev_vru")
                junc = st.checkbox("Near Junction", value=True, key="sev_j")
                ems = st.slider("EMS Response Delay (min)", 3, 60, 22, 1, key="sev_ems")

            sev_submit = st.form_submit_button("Predict Conditional Crash Outcome Severity", use_container_width=True)

        if sev_submit:
            sres = road_service.run_severity_prediction(
                {
                    "road_category": road_cat,
                    "weather_condition": weather,
                    "lighting_condition": lighting,
                    "road_surface": surface,
                    "posted_speed_kmh": posted_spd,
                    "vehicle_speed_kmh": float(veh_spd),
                    "curvature_index": curv,
                    "visibility_m": float(vis),
                    "vehicles_involved": int(vehs),
                    "heavy_vehicle_involved": int(hv),
                    "vulnerable_road_user_involved": int(vru),
                    "junction_proximity": int(junc),
                    "emergency_response_delay_min": float(ems),
                }
            )
            if sres.get("available"):
                probs = sres["class_probabilities"]
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("Conditional Severity", sres["predicted_severity"], sres["selected_model"])
                with k2:
                    render_kpi_card("Confidence", f"{int(sres['confidence'] * 100)}%", "Synthetic Benchmark")
                with k3:
                    render_kpi_card("Fatal Prob.", f"{probs.get('Fatal', 0):.2f}", f"Serious {probs.get('Serious', 0):.2f} | Minor {probs.get('Minor', 0):.2f}")
                st.dataframe(pd.DataFrame(sres["top_contributing_features"]), use_container_width=True, hide_index=True)

    render_disclaimer(
        "Scientific Distinction: Road Condition Risk, Accident Likelihood, and Conditional Crash Severity are modelled separately. "
        "Supervised models are benchmarked on clearly labelled synthetic development datasets."
    )
