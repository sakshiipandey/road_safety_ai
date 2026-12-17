"""
ROADGUARD AI (Version 1.0) — Scikit-Learn Preprocessing Pipeline Builder.
"""

from __future__ import annotations

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.feature_engineering.features import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    RoadFeatureEngineer,
)


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """
    Construct a leak-free feature engineering + imputation + encoding + scaling pipeline.
    Fitted strictly inside CV folds / training split.
    """
    numeric_cols: List[str] = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    categorical_cols: List[str] = BASE_CATEGORICAL_FEATURES

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", RoadFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def extract_feature_names(fitted_preprocessor: Pipeline) -> List[str]:
    """Return human-readable output feature names from a fitted preprocessor pipeline."""
    ct: ColumnTransformer = fitted_preprocessor.named_steps["column_transformer"]
    names: List[str] = []
    for name, _, cols in ct.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            encoder: OneHotEncoder = ct.named_transformers_["cat"].named_steps["encoder"]
            names.extend(list(encoder.get_feature_names_out(cols)))
    return names
