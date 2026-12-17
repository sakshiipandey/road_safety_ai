"""Page 3: AI Risk Prediction & Explainability Panel."""

from __future__ import annotations

import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    plot_feature_contributions,
    render_disclaimer,
    risk_badge_html,
)


def render() -> None:
    st.markdown("## Hybrid AI Risk Prediction & Explainability")
    st.caption(
        "Compare the transparent rule-based heuristic index with the supervised ML pipeline and inspect local feature explanations."
    )

    with st.form("risk_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            road_category = st.selectbox(
                "Road Category",
                ["National Highway", "State Highway", "Major District Road", "Village Road"],
                index=1,
            )
            surface_condition = st.selectbox(
                "Surface Condition", ["Good", "Fair", "Poor", "Damaged"], index=2
            )
            lighting_status = st.selectbox(
                "Lighting Status", ["Adequate", "Partial", "None"], index=2
            )
            signage_quality = st.selectbox(
                "Signage Quality", ["Good", "Fair", "Inadequate", "Missing"], index=2
            )
        with c2:
            curvature_index = st.slider("Curvature Index (0=Straight, 1=Hairpin)", 0.0, 1.0, 0.72, 0.02)
            intersection_density = st.slider("Intersection Density (/km^2)", 0.0, 10.0, 2.8, 0.2)
            posted_speed_kmh = st.slider("Posted Speed Limit (km/h)", 20, 120, 70, 5)
            road_width_known = st.checkbox("Road width measurement available?", value=True)
            road_width_m = st.number_input("Road Width (m)", 3.0, 20.0, 6.5, 0.5) if road_width_known else None
        with c3:
            weather_condition = st.selectbox(
                "Weather Condition", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"], index=3
            )
            rainfall_mm_hr = st.number_input("Rainfall (mm/hr)", 0.0, 100.0, 14.0, 0.5)
            visibility_known = st.checkbox("Visibility reading available?", value=True)
            visibility_m = st.number_input("Visibility (m)", 50.0, 10000.0, 350.0, 50.0) if visibility_known else None
            nearby_hazards_count = st.number_input("Nearby Reported Hazards", 0, 20, 2, 1)
            historical_incident_count = st.number_input("Prior Incident Records", 0, 50, 2, 1)

        submitted = st.form_submit_button("Run Hybrid Risk Assessment", use_container_width=True)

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
                    {risk_badge_html(rb["risk_tier"])}
                    <p style="margin-top:0.6rem;"><strong>Heuristic Score:</strong> {rb["assessment_score"]} / 100<br/>
                    <strong>Data Completeness:</strong> {rb["data_completeness_pct"]}% |
                    <strong>Confidence:</strong> {rb["confidence_score"]}</p>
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
                        <h4>Supervised ML Prototype ({ml["selected_model"]})</h4>
                        {risk_badge_html(ml["predicted_risk_tier"])}
                        <p style="margin-top:0.6rem;">
                        <strong>Probabilities:</strong> Low {probs.get("Low", 0):.2f} | Med {probs.get("Medium", 0):.2f} | High {probs.get("High", 0):.2f}<br/>
                        <strong>Entropy Uncertainty:</strong> {ml["prediction_uncertainty"]} | <strong>Version:</strong> {ml["model_version"]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Supervised ML artifact not available.")

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.plotly_chart(
                plot_feature_contributions(
                    rb["contributing_factors"],
                    "Rule-Based Point Breakdown",
                ),
                use_container_width=True,
            )
        with c_chart2:
            if ml.get("available"):
                st.plotly_chart(
                    plot_feature_contributions(
                        ml["explanation"]["contributions"],
                        f"Local ML Explanation ({ml['explanation']['method']})",
                    ),
                    use_container_width=True,
                )

        st.markdown("### Risk Explanation & Preventive Recommendations")
        st.write("**Top Contributing Risk Drivers:**")
        for d in rb["top_risk_drivers"]:
            st.write(f"- **{d['factor']}** (`{d['observed_value']}`): +{d['points']} pts — {d['rationale']}")

        if rb["missing_factors"]:
            st.warning(f"Missing Input Factors: {', '.join(rb['missing_factors'])}")

        st.write("**Recommended Preventive Actions:**")
        for act in rb["recommended_actions"]:
            st.write(f"- {act}")

        render_disclaimer(
            "Model Transparency: Rule-based scores are deterministic heuristics. Supervised ML predictions "
            "reflect patterns from the synthetic development benchmark unless retrained on verified corridor crash logs."
        )
