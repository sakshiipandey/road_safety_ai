"""
ROADGUARD AI 2.0 — Weather-Aware Risk Intelligence Engine.

Combines meteorological observations & forecasts with physical road infrastructure
features (curvature, surface condition, drainage quality, lighting) to generate
compound weather-infrastructure risk scores and contextual advisories.
"""

from __future__ import annotations

from typing import Any, Dict, List


class WeatherRiskEngine:
    """Evaluates compound weather-infrastructure vulnerability for a road segment."""

    def assess_weather_exposure(
        self,
        segment: Dict[str, Any],
        weather: Dict[str, Any],
    ) -> Dict[str, Any]:
        rainfall = float(weather.get("rainfall_mm_hr") or 0.0)
        visibility = float(weather.get("visibility_m") if weather.get("visibility_m") is not None else 5000.0)
        wind = float(weather.get("wind_speed_kmh") or 10.0)
        temp = float(weather.get("temperature_c") or 26.0)
        condition = str(weather.get("weather_condition") or "Clear")

        surface = str(segment.get("surface_condition") or "Fair")
        drainage = str(segment.get("drainage_quality") or "Fair")
        curvature = float(segment.get("curvature_index") or 0.25)
        lighting = str(segment.get("lighting_status") or "Partial")

        # Compound interaction scores
        hydroplaning_risk = min(
            100.0,
            rainfall * 3.2
            + (18.0 if drainage == "Poor" else (8.0 if drainage == "Fair" else 0.0))
            + (15.0 if surface in ("Poor", "Damaged") else 0.0),
        )
        visibility_risk = min(
            100.0,
            (65.0 if visibility < 300 else (40.0 if visibility < 800 else (15.0 if visibility < 1500 else 2.0)))
            + (18.0 if lighting == "None" else (8.0 if lighting == "Partial" else 0.0))
            + curvature * 20.0,
        )
        wind_thermal_risk = min(
            100.0,
            max(0.0, (wind - 20.0) * 1.8) + (12.0 if temp >= 40.0 or temp <= 4.0 else 0.0),
        )

        compound_score = round(
            0.45 * hydroplaning_risk + 0.40 * visibility_risk + 0.15 * wind_thermal_risk,
            1,
        )
        tier = "High" if compound_score >= 55.0 else ("Medium" if compound_score >= 28.0 else "Low")

        advisories: List[str] = list(weather.get("warnings", []))
        if hydroplaning_risk >= 45.0:
            advisories.append(
                f"Compound Surface-Rain Alert: {condition} ({rainfall:.1f} mm/hr) on {surface} pavement with {drainage} drainage increases skidding & waterlogging risk."
            )
        if visibility_risk >= 45.0:
            advisories.append(
                f"Night/Fog Curve Alert: {int(visibility)} m visibility with {lighting} lighting ahead of curvature {curvature:.2f}."
            )
        if not advisories:
            advisories.append("Weather conditions pose low compound hazard; continue routine speed compliance.")

        # Scan 24h forecast window if available to flag upcoming adverse peak
        forecast_peak = None
        forecast_list = weather.get("forecast_24h", [])
        if forecast_list:
            worst_hr = max(
                forecast_list,
                key=lambda h: float(h.get("precipitation_mm_hr", 0.0)) * 5.0
                + (500.0 / max(float(h.get("visibility_m", 5000.0)), 50.0)),
            )
            forecast_peak = {
                "time": worst_hr.get("time"),
                "condition": worst_hr.get("weather_condition"),
                "precipitation_mm_hr": worst_hr.get("precipitation_mm_hr"),
                "visibility_m": worst_hr.get("visibility_m"),
                "data_type": "FORECAST",
            }

        return {
            "segment_id": segment.get("segment_id"),
            "observation_type": weather.get("observation_type", "CURRENT_OBSERVATION"),
            "weather_source": weather.get("source", "open_meteo"),
            "compound_weather_risk_score": compound_score,
            "weather_risk_tier": tier,
            "sub_indices": {
                "hydroplaning_drainage_risk": round(hydroplaning_risk, 1),
                "visibility_lighting_curve_risk": round(visibility_risk, 1),
                "wind_thermal_risk": round(wind_thermal_risk, 1),
            },
            "advisories": advisories,
            "forecast_24h_peak_risk": forecast_peak,
        }
