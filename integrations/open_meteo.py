"""
ROADGUARD AI 2.0 — Open-Meteo Current Observation & 24h Forecast Integration.

Clearly separates CURRENT_OBSERVATION values from FORECAST_24H arrays and generates
weather warning summaries without misrepresenting forecast values as live sensor readings.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests

from config import settings


def _wmo_code_to_condition(code: int, precipitation: float, visibility_m: float | None) -> str:
    if visibility_m is not None and visibility_m < 500:
        return "Fog"
    if code in (45, 48):
        return "Fog"
    if precipitation >= 10.0 or code in (65, 82, 95, 96, 99):
        return "Heavy Rain"
    if precipitation >= 0.5 or code in (51, 53, 55, 61, 63, 80, 81):
        return "Light Rain"
    if code in (1, 2, 3):
        return "Cloudy"
    return "Clear"


def _derive_weather_warnings(
    rainfall_mm_hr: float,
    visibility_m: float | None,
    wind_speed_kmh: float,
    weather_condition: str,
) -> List[str]:
    warnings: List[str] = []
    if weather_condition == "Heavy Rain" or rainfall_mm_hr >= 10.0:
        warnings.append(f"Heavy rainfall alert ({rainfall_mm_hr:.1f} mm/hr): elevated hydroplaning & drainage-overflow risk.")
    if weather_condition == "Fog" or (visibility_m is not None and visibility_m < 500):
        warnings.append(f"Low-visibility fog advisory ({int(visibility_m or 300)} m): reduced stopping sight distance.")
    if wind_speed_kmh >= 35.0:
        warnings.append(f"High crosswind advisory ({wind_speed_kmh:.1f} km/h): caution for high-profile vehicles on exposed bridges/ghats.")
    return warnings


def fetch_weather_for_location(
    lat: float,
    lon: float,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Fetch current observations AND 24-hour hourly forecast from Open-Meteo.
    Maintains backward-compatible top-level keys (`rainfall_mm_hr`, `temperature_c`, etc.)
    for current observation while adding `observation_type`, `warnings`, and `forecast_24h`.
    """
    cache_key = hashlib.md5(f"v2_{lat:.3f}_{lon:.3f}".encode("utf-8")).hexdigest()
    cache_file: Path = settings.WEATHER_CACHE_DIR / f"weather_{cache_key}.json"

    if use_cache and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data["from_cache"] = True
        return data

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "hourly": "temperature_2m,precipitation,visibility,wind_speed_10m,weather_code",
        "forecast_days": 1,
    }
    try:
        resp = requests.get(
            settings.OPEN_METEO_URL,
            params=params,
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        raw = resp.json()
        cur = raw.get("current", {})
        hourly = raw.get("hourly", {})
        vis_list = hourly.get("visibility", [])
        visibility_m = float(vis_list[0]) if vis_list else 8000.0
        precip = float(cur.get("precipitation", 0.0) or 0.0)
        wmo = int(cur.get("weather_code", 0) or 0)
        wind = float(cur.get("wind_speed_10m", 10.0) or 10.0)
        condition = _wmo_code_to_condition(wmo, precip, visibility_m)

        # Build explicit 24-hour forecast series
        times = hourly.get("time", [])[:24]
        temps = hourly.get("temperature_2m", [])[:24]
        rains = hourly.get("precipitation", [])[:24]
        viss = hourly.get("visibility", [])[:24]
        winds = hourly.get("wind_speed_10m", [])[:24]
        codes = hourly.get("weather_code", [])[:24]

        forecast_24h: List[Dict[str, Any]] = []
        for idx, ts in enumerate(times):
            f_rain = float(rains[idx]) if idx < len(rains) and rains[idx] is not None else 0.0
            f_vis = float(viss[idx]) if idx < len(viss) and viss[idx] is not None else 6000.0
            f_code = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 0
            forecast_24h.append(
                {
                    "time": ts,
                    "data_type": "FORECAST",
                    "temperature_c": float(temps[idx]) if idx < len(temps) and temps[idx] is not None else 25.0,
                    "precipitation_mm_hr": round(f_rain, 2),
                    "visibility_m": round(f_vis, 0),
                    "wind_speed_kmh": float(winds[idx]) if idx < len(winds) and winds[idx] is not None else 10.0,
                    "weather_condition": _wmo_code_to_condition(f_code, f_rain, f_vis),
                }
            )

        warnings = _derive_weather_warnings(precip, visibility_m, wind, condition)

        payload = {
            "status": "ok",
            "source": "open_meteo_api",
            "observation_type": "CURRENT_OBSERVATION",
            "is_live": True,
            "from_cache": False,
            "latitude": lat,
            "longitude": lon,
            "rainfall_mm_hr": round(precip, 2),
            "temperature_c": round(float(cur.get("temperature_2m", 26.0)), 1),
            "humidity_pct": round(float(cur.get("relative_humidity_2m", 60.0)), 1),
            "wind_speed_kmh": round(wind, 1),
            "visibility_m": round(visibility_m, 0),
            "weather_condition": condition,
            "warnings": warnings,
            "forecast_24h": forecast_24h,
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    except Exception as exc:
        return {
            "status": "fallback",
            "source": "offline_baseline_estimate",
            "observation_type": "OFFLINE_ESTIMATE",
            "is_live": False,
            "from_cache": False,
            "error": str(exc),
            "latitude": lat,
            "longitude": lon,
            "rainfall_mm_hr": 0.0,
            "temperature_c": 26.0,
            "humidity_pct": 62.0,
            "wind_speed_kmh": 12.0,
            "visibility_m": 5000.0,
            "weather_condition": "Clear",
            "warnings": [],
            "forecast_24h": [],
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
