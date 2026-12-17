"""
ROADGUARD AI 2.0 — Accident Severity Prediction Training Pipeline.

Models crash outcome severity (`Minor`, `Serious`, `Fatal`) given an incident
context — strictly separated from accident/infrastructure occurrence likelihood.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import settings
from ml.data_ingestion.generator import generate_synthetic_severity_dataset
from ml.evaluation.evaluate import evaluate_classifier

SEVERITY_CLASSES: List[str] = ["Minor", "Serious", "Fatal"]
SEVERITY_TO_INT: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(SEVERITY_CLASSES)}

SEVERITY_CATEGORICAL: List[str] = [
    "road_category",
    "weather_condition",
    "lighting_condition",
    "road_surface",
]
SEVERITY_NUMERIC: List[str] = [
    "posted_speed_kmh",
    "vehicle_speed_kmh",
    "curvature_index",
    "visibility_m",
    "vehicles_involved",
    "heavy_vehicle_involved",
    "vulnerable_road_user_involved",
    "junction_proximity",
    "emergency_response_delay_min",
]
SEVERITY_FEATURES: List[str] = SEVERITY_CATEGORICAL + SEVERITY_NUMERIC


def _build_severity_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                SEVERITY_NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                SEVERITY_CATEGORICAL,
            ),
        ],
        remainder="drop",
    )


def train_severity_models(
    df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    random_state: int = 99,
) -> Dict[str, Any]:
    """Train, calibrate, evaluate, and save the Accident Severity Prediction model."""
    target_dir = models_dir or settings.ML_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    if df is None:
        df = generate_synthetic_severity_dataset(n_samples=1600, seed=random_state)

    is_synthetic = bool(df.get("is_synthetic_development_data", pd.Series([True])).iloc[0])
    cleaned = df.drop_duplicates(subset=SEVERITY_FEATURES).copy()
    cleaned = cleaned[cleaned["severity"].isin(SEVERITY_CLASSES)].copy()

    X = cleaned[SEVERITY_FEATURES].copy()
    y = cleaned["severity"].map(SEVERITY_TO_INT).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    candidates: Dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=1200, class_weight="balanced", random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=3, class_weight="balanced_subsample", random_state=random_state, n_jobs=1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.07, max_depth=5, random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, learning_rate=0.07, max_depth=4, subsample=0.85, colsample_bytree=0.85, eval_metric="mlogloss", random_state=random_state, n_jobs=1, nthread=1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    comparison: Dict[str, Any] = {}
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", _build_severity_preprocessor()), ("classifier", est)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1_macro", "accuracy"], n_jobs=1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)
        metrics = evaluate_classifier(y_test, y_pred, y_proba, SEVERITY_CLASSES)
        comparison[name] = {
            "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "test_metrics": metrics,
        }
        fitted_pipes[name] = pipe

    best_name = max(
        comparison.keys(),
        key=lambda m: (comparison[m]["test_metrics"]["f1_macro"], comparison[m]["cv_f1_macro_mean"]),
    )
    best_pipe = fitted_pipes[best_name]
    cal_pipe = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=3)
    cal_pipe.fit(X_train, y_train)
    cal_metrics = evaluate_classifier(y_test, cal_pipe.predict(X_test), cal_pipe.predict_proba(X_test), SEVERITY_CLASSES)

    use_cal = (
        (cal_metrics.get("brier_score_macro") or 1.0)
        <= (comparison[best_name]["test_metrics"].get("brier_score_macro") or 1.0)
    )
    final_model = cal_pipe if use_cal else best_pipe

    joblib.dump(final_model, target_dir / "roadguard_severity_model.joblib")
    joblib.dump(best_pipe, target_dir / "roadguard_severity_model_uncalibrated.joblib")

    version = f"rg-sev-v2.0-{best_name.lower()}"
    meta = {
        "model_version": version,
        "selected_model": best_name,
        "probability_calibrated": bool(use_cal),
        "classes": SEVERITY_CLASSES,
        "features": SEVERITY_FEATURES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": {lbl: int((cleaned["severity"] == lbl).sum()) for lbl in SEVERITY_CLASSES},
        "is_synthetic_development_data": is_synthetic,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_disclaimer": (
            "Estimates conditional crash outcome severity (Minor/Serious/Fatal) given collision context. "
            "Distinct from crash likelihood; trained on synthetic development benchmark data."
        ),
    }
    (target_dir / "severity_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (target_dir / "severity_evaluation.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "selected_model": best_name,
                "calibrated_test_metrics": cal_metrics,
                "is_synthetic_development_data": is_synthetic,
                "models": comparison,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {"model_version": version, "selected_model": best_name, "comparison": comparison}


if __name__ == "__main__":
    print(json.dumps(train_severity_models(), indent=2))
