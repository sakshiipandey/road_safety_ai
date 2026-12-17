"""
ROADGUARD AI (Version 1.0) — Open-Meteo Weather Integration with Local Caching.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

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


def fetch_weather_for_location(
    lat: float,
    lon: float,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Fetch current meteorological observations from Open-Meteo with local caching."""
    cache_key = hashlib.md5(f"{lat:.3f}_{lon:.3f}".encode("utf-8")).hexdigest()
    cache_file: Path = settings.WEATHER_CACHE_DIR / f"weather_{cache_key}.json"

    if use_cache and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data["from_cache"] = True
        return data

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "hourly": "visibility",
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
        vis_list = raw.get("hourly", {}).get("visibility", [])
        visibility_m = float(vis_list[0]) if vis_list else 8000.0
        precip = float(cur.get("precipitation", 0.0) or 0.0)
        wmo = int(cur.get("weather_code", 0) or 0)

        payload = {
            "status": "ok",
            "source": "open_meteo_api",
            "is_live": True,
            "from_cache": False,
            "latitude": lat,
            "longitude": lon,
            "rainfall_mm_hr": round(precip, 2),
            "temperature_c": round(float(cur.get("temperature_2m", 26.0)), 1),
            "humidity_pct": round(float(cur.get("relative_humidity_2m", 60.0)), 1),
            "wind_speed_kmh": round(float(cur.get("wind_speed_10m", 10.0)), 1),
            "visibility_m": round(visibility_m, 0),
            "weather_condition": _wmo_code_to_condition(wmo, precip, visibility_m),
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    except Exception as exc:
        return {
            "status": "fallback",
            "source": "offline_baseline_estimate",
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
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
