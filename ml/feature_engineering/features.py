"""
ROADGUARD AI (Version 1.0) — Domain Feature Engineering Transformer.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_CATEGORICAL_FEATURES: List[str] = [
    "road_category",
    "surface_condition",
    "lighting_status",
    "signage_quality",
    "weather_condition",
    "traffic_density_level",
]

BASE_NUMERIC_FEATURES: List[str] = [
    "road_width_m",
    "curvature_index",
    "intersection_density",
    "gradient_pct",
    "rainfall_mm_hr",
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "visibility_m",
    "posted_speed_kmh",
    "nearby_hazards_count",
    "historical_incident_count",
]

ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "curvature_speed_interaction",
    "wet_surface_hazard_index",
    "low_visibility_flag",
    "unlit_curve_interaction",
]

ALL_INPUT_FEATURES: List[str] = BASE_CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES


class RoadFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leak-free scikit-learn transformer that derives physics- and domain-informed
    interaction features from road geometry, surface, speed, and weather inputs.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        for col in BASE_NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in BASE_CATEGORICAL_FEATURES:
            if col not in df.columns:
                df[col] = "Unknown"
            df[col] = df[col].fillna("Unknown").astype(str)

        curvature = df["curvature_index"].fillna(0.3).clip(0.0, 1.0)
        speed = df["posted_speed_kmh"].fillna(60.0).clip(10.0, 140.0)
        rainfall = df["rainfall_mm_hr"].fillna(0.0).clip(lower=0.0)
        visibility = df["visibility_m"].fillna(3000.0).clip(lower=10.0)

        surface_poor = df["surface_condition"].isin(["Poor", "Damaged"]).astype(float)
        unlit = df["lighting_status"].isin(["None", "Partial"]).astype(float)

        df["curvature_speed_interaction"] = np.round(curvature * (speed / 80.0), 4)
        df["wet_surface_hazard_index"] = np.round(
            np.log1p(rainfall) * (1.0 + surface_poor), 4
        )
        df["low_visibility_flag"] = (visibility < 500.0).astype(float)
        df["unlit_curve_interaction"] = np.round(curvature * unlit, 4)

        ordered_cols = BASE_CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
        return df[ordered_cols]
