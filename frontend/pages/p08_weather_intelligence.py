"""Page 8: Weather Intelligence & Spoken Safety Advisories."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.services import road_service
from frontend.components.ui_components import (
    play_base64_audio,
    plotly_template,
    render_disclaimer,
    render_kpi_card,
)
from intelligence.multilingual import SUPPORTED_LANGUAGES, MultilingualService


def render() -> None:
    st.markdown("## Weather-Aware Risk Intelligence & Spoken Advisories")
    st.caption(
        "Combines Open-Meteo current observations & 24-hour forecast windows with corridor geometry, surface, and drainage."
    )

    segments = road_service.list_road_segments_enriched()
    sel_id = st.selectbox(
        "Select Corridor",
        [s["segment_id"] for s in segments],
        format_func=lambda sid: next((f"{s['segment_id']} — {s['name']} ({s.get('state')})" for s in segments if s["segment_id"] == sid), sid),
    )
    seg = next(s for s in segments if s["segment_id"] == sel_id)

    bundle = road_service.run_weather_risk_assessment(sel_id)
    w = bundle["weather"]
    wr = bundle["weather_risk"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Weather Risk Index", f"{wr['compound_weather_risk_score']}/100", f"Tier: {wr['weather_risk_tier']}")
    with k2:
        render_kpi_card("Current Condition", w["weather_condition"], w["observation_type"])
    with k3:
        render_kpi_card("Rainfall / Wind", f"{w['rainfall_mm_hr']} mm/h", f"Wind {w['wind_speed_kmh']} km/h")
    with k4:
        render_kpi_card("Visibility / Temp", f"{int(w.get('visibility_m') or 5000)} m", f"Temp {w['temperature_c']} C")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Compound Road-Weather Sub-Indices")
        st.json(wr["sub_indices"])
        for adv in wr["advisories"]:
            st.info(adv)

    with c2:
        adv_spd = road_service.run_speed_advisory(
            {
                "posted_speed_kmh": int(seg["posted_speed_kmh"]),
                "road_category": seg["road_category"],
                "surface_condition": seg["surface_condition"],
                "weather_condition": w["weather_condition"],
                "rainfall_mm_hr": float(w["rainfall_mm_hr"]),
                "visibility_m": w.get("visibility_m"),
                "curvature_index": float(seg["curvature_index"]),
                "traffic_density_level": seg.get("traffic_density_level", "Moderate"),
            }
        )
        st.markdown("#### Contextual Speed Safety Advisory")
        st.metric("Suggested Cautionary Max", f"{adv_spd['suggested_cautionary_max_kmh']} km/h", f"Posted: {adv_spd['posted_speed_kmh']} km/h")
        st.warning(adv_spd["headline_warning"])

        spk_lang = st.selectbox("Spoken Advisory Language", list(SUPPORTED_LANGUAGES.keys()), index=0)
        if st.button("Speak Weather & Speed Advisory (Bulbul v4 Flash)", use_container_width=True):
            tts_msg = f"Road advisory for {seg['name']}: {adv_spd['headline_warning']} Suggested cautionary max speed {adv_spd['suggested_cautionary_max_kmh']} kilometers per hour."
            tts_res = MultilingualService().synthesize_voice_response(tts_msg, lang_code=spk_lang)
            st.caption(f"Mode: `{tts_res.get('provider_mode')}` — {tts_res.get('text')}")
            play_base64_audio(tts_res.get("audio_base64"))

    if w.get("forecast_24h"):
        df_fc = pd.DataFrame(w["forecast_24h"])
        fig = px.line(
            df_fc,
            x="time",
            y=["precipitation_mm_hr", "wind_speed_kmh"],
            title="Open-Meteo 24-Hour Forecast (Clearly Labelled Forecast — NOT Live Sensor)",
            markers=True,
        )
        fig.update_layout(template=plotly_template(), paper_bgcolor="rgba(0,0,0,0)", height=310)
        st.plotly_chart(fig, use_container_width=True)

    render_disclaimer(
        "Weather Data Integrity: Current observations (`CURRENT_OBSERVATION`) are strictly separated from 24-hour `FORECAST` series. "
        "Speed advisories are non-binding safety guidance."
    )
