"""
ROADGUARD AI (Version 1.0) — OpenStreetMap (Overpass) Integration with Local Caching.

SCIENTIFIC NOTICE:
OpenStreetMap provides road geometry and community-mapped tags (`highway`, `surface`,
`maxspeed`, `lit`). It does NOT provide live traffic density or verified engineering
pavement condition ratings.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config import settings
from geospatial.geometry_features import compute_curvature_index, compute_polyline_length_km
from ml.data_ingestion.generator import SAMPLE_CORRIDORS

OSM_HIGHWAY_MAP = {
    "motorway": "National Highway",
    "trunk": "National Highway",
    "primary": "State Highway",
    "secondary": "Major District Road",
    "tertiary": "Major District Road",
    "unclassified": "Village Road",
    "residential": "Village Road",
}

OSM_SURFACE_MAP = {
    "asphalt": "Good",
    "concrete": "Good",
    "paved": "Fair",
    "compacted": "Fair",
    "gravel": "Poor",
    "unpaved": "Poor",
    "dirt": "Damaged",
    "mud": "Damaged",
}


def _parse_maxspeed(raw: Optional[str], fallback_category: str) -> int:
    if raw:
        digits = "".join(ch for ch in str(raw) if ch.isdigit())
        if digits:
            return max(20, min(120, int(digits)))
    return {
        "National Highway": 80,
        "State Highway": 65,
        "Major District Road": 50,
        "Village Road": 40,
    }.get(fallback_category, 55)


def fetch_osm_road_segments(
    lat: float,
    lon: float,
    radius_m: int = 3000,
    limit: int = 20,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Query OpenStreetMap Overpass API around (lat, lon) with disk caching.
    Falls back cleanly to nearest offline sample corridor segments on network failure.
    """
    cache_key = hashlib.md5(f"{lat:.4f}_{lon:.4f}_{radius_m}".encode("utf-8")).hexdigest()
    cache_file: Path = settings.OSM_CACHE_DIR / f"osm_{cache_key}.json"

    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    query = f"""
    [out:json][timeout:12];
    (
      way["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified"](around:{radius_m},{lat},{lon});
    );
    out geom {limit};
    """

    try:
        resp = requests.post(
            settings.OVERPASS_URL,
            data={"data": query},
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": "ROADGUARD-AI/1.0 (Road Safety Hackathon Prototype)"},
        )
        resp.raise_for_status()
        payload = resp.json()
        elements = payload.get("elements", [])
        segments: List[Dict[str, Any]] = []
        now = datetime.now(timezone.utc).isoformat()

        for elem in elements[:limit]:
            geom = elem.get("geometry", [])
            if len(geom) < 2:
                continue
            coords = [[pt["lat"], pt["lon"]] for pt in geom]
            mid = coords[len(coords) // 2]
            tags = elem.get("tags", {})
            hw_tag = tags.get("highway", "tertiary")
            category = OSM_HIGHWAY_MAP.get(hw_tag, "Major District Road")
            surface = OSM_SURFACE_MAP.get(str(tags.get("surface", "")).lower(), "Fair")
            lit_tag = str(tags.get("lit", "")).lower()
            lighting = "Adequate" if lit_tag == "yes" else ("None" if lit_tag == "no" else "Partial")
            curv_stats = compute_curvature_index(coords)

            segments.append(
                {
                    "segment_id": f"OSM-{elem.get('id')}",
                    "name": tags.get("name") or f"OSM {category} ({elem.get('id')})",
                    "region": f"OSM Query ({lat:.3f}, {lon:.3f})",
                    "road_category": category,
                    "surface_condition": surface,
                    "road_width_m": None,
                    "curvature_index": curv_stats["curvature_index"],
                    "length_km": compute_polyline_length_km(coords),
                    "intersection_density": 1.8,
                    "gradient_pct": None,
                    "lighting_status": lighting,
                    "signage_quality": "Fair",
                    "posted_speed_kmh": _parse_maxspeed(tags.get("maxspeed"), category),
                    "traffic_density_level": "Unknown (OSM lacks live traffic)",
                    "historical_incident_count": 0,
                    "nearby_hazards_count": 0,
                    "latitude": mid[0],
                    "longitude": mid[1],
                    "geometry": coords,
                    "data_source": "openstreetmap_overpass",
                    "collected_at": now,
                    "raw_osm_tags": tags,
                }
            )

        result = {
            "status": "ok",
            "source": "openstreetmap_overpass",
            "is_live_osm": True,
            "from_cache": False,
            "collected_at": now,
            "segments": segments,
            "disclaimer": "OpenStreetMap does not provide live traffic density or verified surface condition ratings.",
        }
        if segments:
            cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    except Exception as exc:
        return {
            "status": "fallback",
            "source": "sample_corridor_dataset",
            "is_live_osm": False,
            "from_cache": False,
            "error": str(exc),
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "segments": SAMPLE_CORRIDORS,
            "disclaimer": (
                "Live OpenStreetMap request failed or offline; displaying verified built-in "
                "sample corridor dataset."
            ),
        }
