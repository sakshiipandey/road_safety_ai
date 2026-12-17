"""
ROADGUARD AI (Version 1.0) — External Reference Context & Data Enrichment Coordinator.
"""

from __future__ import annotations

from typing import Any, Dict

from integrations.open_meteo import fetch_weather_for_location
from integrations.openstreetmap import fetch_osm_road_segments

# Macro-level national/rural road safety reference context (MoRTH framing)
# Explicitly NOT used as individual road-segment supervised training labels.
MORTH_REFERENCE_CONTEXT: Dict[str, Any] = {
    "source": "Ministry of Road Transport and Highways (MoRTH) — Aggregate Reference Framing",
    "key_observations": [
        "Highways (NH & SH) account for a disproportionate share of road fatalities despite representing a small fraction of total road length.",
        "Over-speeding remains the leading macro-level contributing factor reported in national highway safety summaries.",
        "Rural and non-urban stretches face elevated severity due to delayed emergency response, limited lighting, and mixed traffic.",
    ],
    "statistical_caveat": (
        "Aggregate national/state statistics cannot be mapped directly onto individual "
        "road segments as crash ground truth."
    ),
}


def enrich_location_context(lat: float, lon: float, radius_m: int = 2500) -> Dict[str, Any]:
    """Retrieve cached/live OSM segments and Open-Meteo weather context for a coordinate."""
    osm_data = fetch_osm_road_segments(lat=lat, lon=lon, radius_m=radius_m)
    weather_data = fetch_weather_for_location(lat=lat, lon=lon)
    return {
        "road_network": osm_data,
        "weather": weather_data,
        "morth_context": MORTH_REFERENCE_CONTEXT,
    }
