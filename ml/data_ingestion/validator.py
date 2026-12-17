"""
ROADGUARD AI (Version 1.0) — Data Validation, Deduplication & Provenance Analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REQUIRED_ML_COLUMNS: Tuple[str, ...] = (
    "road_category",
    "surface_condition",
    "curvature_index",
    "intersection_density",
    "lighting_status",
    "signage_quality",
    "rainfall_mm_hr",
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "weather_condition",
    "posted_speed_kmh",
)

OPTIONAL_ML_COLUMNS: Tuple[str, ...] = (
    "road_width_m",
    "gradient_pct",
    "visibility_m",
    "traffic_density_level",
    "nearby_hazards_count",
    "historical_incident_count",
)


@dataclass
class ValidationReport:
    total_rows: int
    valid_rows: int
    duplicate_rows_removed: int
    invalid_coordinate_rows: int
    missing_summary: Dict[str, Dict[str, Any]]
    schema_errors: List[str]
    is_valid: bool
    provenance: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_coordinates(lat: Optional[float], lon: Optional[float]) -> bool:
    """Validate geographic WGS84 coordinate bounds."""
    if lat is None or lon is None:
        return False
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False
    if np.isnan(lat_f) or np.isnan(lon_f):
        return False
    return -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    provenance: str = "unknown",
    target_col: Optional[str] = "risk_tier",
    dedup_subset: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """
    Validate schema, check coordinate bounds, remove exact duplicates,
    and produce missing-value & provenance diagnostics.
    """
    schema_errors: List[str] = []
    if df is None or df.empty:
        report = ValidationReport(
            total_rows=0,
            valid_rows=0,
            duplicate_rows_removed=0,
            invalid_coordinate_rows=0,
            missing_summary={},
            schema_errors=["Dataset is empty."],
            is_valid=False,
            provenance=provenance,
        )
        return pd.DataFrame(), report

    cleaned = df.copy()
    total_rows = len(cleaned)

    for col in REQUIRED_ML_COLUMNS:
        if col not in cleaned.columns:
            schema_errors.append(f"Missing required column: {col}")

    if target_col and target_col not in cleaned.columns:
        schema_errors.append(f"Missing target column: {target_col}")

    invalid_coord_rows = 0
    if "latitude" in cleaned.columns and "longitude" in cleaned.columns:
        coord_mask = cleaned.apply(
            lambda r: validate_coordinates(r.get("latitude"), r.get("longitude")),
            axis=1,
        )
        invalid_coord_rows = int((~coord_mask).sum())
        cleaned = cleaned.loc[coord_mask].copy()

    # Deduplication before any train/test split to prevent split leakage
    before_dedup = len(cleaned)
    if dedup_subset:
        existing_subset = [c for c in dedup_subset if c in cleaned.columns]
        if existing_subset:
            cleaned = cleaned.drop_duplicates(subset=existing_subset).copy()
    else:
        feature_cols = [
            c for c in REQUIRED_ML_COLUMNS + OPTIONAL_ML_COLUMNS if c in cleaned.columns
        ]
        if feature_cols:
            cleaned = cleaned.drop_duplicates(subset=feature_cols).copy()
    duplicate_rows_removed = before_dedup - len(cleaned)

    # Range sanity checks
    if "humidity_pct" in cleaned.columns:
        cleaned["humidity_pct"] = pd.to_numeric(
            cleaned["humidity_pct"], errors="coerce"
        ).clip(0.0, 100.0)
    if "rainfall_mm_hr" in cleaned.columns:
        cleaned["rainfall_mm_hr"] = pd.to_numeric(
            cleaned["rainfall_mm_hr"], errors="coerce"
        ).clip(lower=0.0)
    if "posted_speed_kmh" in cleaned.columns:
        cleaned["posted_speed_kmh"] = pd.to_numeric(
            cleaned["posted_speed_kmh"], errors="coerce"
        ).clip(10.0, 140.0)
    if "curvature_index" in cleaned.columns:
        cleaned["curvature_index"] = pd.to_numeric(
            cleaned["curvature_index"], errors="coerce"
        ).clip(0.0, 1.0)

    missing_summary: Dict[str, Dict[str, Any]] = {}
    for col in cleaned.columns:
        n_miss = int(cleaned[col].isna().sum())
        missing_summary[col] = {
            "missing_count": n_miss,
            "missing_pct": round((n_miss / max(len(cleaned), 1)) * 100.0, 2),
        }

    is_valid = len(schema_errors) == 0 and len(cleaned) > 0
    report = ValidationReport(
        total_rows=total_rows,
        valid_rows=len(cleaned),
        duplicate_rows_removed=duplicate_rows_removed,
        invalid_coordinate_rows=invalid_coord_rows,
        missing_summary=missing_summary,
        schema_errors=schema_errors,
        is_valid=is_valid,
        provenance=provenance,
    )
    return cleaned, report
