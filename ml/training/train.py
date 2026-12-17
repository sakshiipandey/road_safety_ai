"""
ROADGUARD AI 2.0 — Supervised ML Training, Tuning, Calibration & Spatial CV Pipeline.

Trains and benchmarks:
- Logistic Regression (Baseline)
- Random Forest
- XGBoost
- LightGBM (when installed) + HistGradientBoostingClassifier

Evaluates with:
- 5-Fold StratifiedKFold CV
- 5-Fold StratifiedGroupKFold Spatial/Corridor CV (prevents geographic leakage)
- Hyperparameter search on top tree/ensemble candidates
- Isotonic/Sigmoid probability calibration (CalibratedClassifierCV)
- Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score & Confusion Matrix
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import settings
from ml.data_ingestion.generator import (
    generate_synthetic_dev_dataset,
    save_sample_corridors,
)
from ml.data_ingestion.validator import validate_and_clean_dataframe
from ml.evaluation.evaluate import evaluate_classifier
from ml.feature_engineering.features import ALL_INPUT_FEATURES
from ml.preprocessing.pipeline import build_preprocessor, extract_feature_names

RISK_CLASSES: List[str] = ["Low", "Medium", "High"]
LABEL_TO_INT: Dict[str, int] = {label: idx for idx, label in enumerate(RISK_CLASSES)}


def _build_candidate_models(random_state: int) -> Dict[str, Any]:
    models: Dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=260,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.07,
            max_depth=5,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            learning_rate=0.07,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=1,
            nthread=1,
        ),
    }
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        models["LightGBM"] = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.06,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )
    except Exception:
        pass
    return models


def train_and_evaluate_models(
    df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train, tune, calibrate, spatially validate, and serialize ROADGUARD AI 2.0 risk model."""
    target_dir = models_dir or settings.ML_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    save_sample_corridors()

    if df is None:
        df = generate_synthetic_dev_dataset(n_samples=1500, seed=random_state)

    is_synthetic = bool(
        df.get("is_synthetic_development_data", pd.Series([True])).iloc[0]
    )

    cleaned_df, validation_report = validate_and_clean_dataframe(
        df,
        provenance="synthetic_dev_road_segments" if is_synthetic else "external_labelled_dataset",
        target_col="risk_tier",
    )
    if not validation_report.is_valid:
        raise ValueError(f"Dataset validation failed: {validation_report.schema_errors}")

    cleaned_df = cleaned_df[cleaned_df["risk_tier"].isin(RISK_CLASSES)].copy()
    X = cleaned_df[ALL_INPUT_FEATURES].copy()
    y = cleaned_df["risk_tier"].map(LABEL_TO_INT).to_numpy()
    groups = (
        cleaned_df["corridor_cluster"].astype(str).to_numpy()
        if "corridor_cluster" in cleaned_df.columns
        else np.array([f"G-{i % 10}" for i in range(len(cleaned_df))])
    )

    class_distribution = {
        label: int((cleaned_df["risk_tier"] == label).sum()) for label in RISK_CLASSES
    }

    # Stratified split after deduplication; retain group alignment for spatial CV check
    idx_all = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        idx_all,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    candidates = _build_candidate_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    spatial_cv = StratifiedGroupKFold(n_splits=5)

    comparison_results: Dict[str, Any] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("classifier", estimator),
            ]
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1_macro", "precision_macro", "recall_macro", "accuracy"],
            n_jobs=1,
        )
        spatial_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            groups=groups_train,
            cv=spatial_cv,
            scoring=["f1_macro", "accuracy"],
            n_jobs=1,
        )

        # Lightweight hyperparameter tuning for key models
        if model_name == "LogisticRegression":
            search = RandomizedSearchCV(
                pipe,
                param_distributions={"classifier__C": [0.2, 0.5, 1.0, 2.0, 5.0]},
                n_iter=5,
                cv=3,
                scoring="f1_macro",
                random_state=random_state,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            best_params = search.best_params_
        elif model_name == "RandomForest":
            search = RandomizedSearchCV(
                pipe,
                param_distributions={
                    "classifier__n_estimators": [200, 280],
                    "classifier__max_depth": [10, 14, None],
                    "classifier__min_samples_leaf": [2, 3, 5],
                },
                n_iter=4,
                cv=3,
                scoring="f1_macro",
                random_state=random_state,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            best_params = search.best_params_
        else:
            pipe.fit(X_train, y_train)
            fitted_pipe = pipe
            best_params = {}

        y_pred = fitted_pipe.predict(X_test)
        y_proba = fitted_pipe.predict_proba(X_test) if hasattr(fitted_pipe, "predict_proba") else None
        test_metrics = evaluate_classifier(y_test, y_pred, y_proba, RISK_CLASSES)

        comparison_results[model_name] = {
            "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
            "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "spatial_cv_f1_macro_mean": round(float(np.mean(spatial_scores["test_f1_macro"])), 4),
            "spatial_cv_accuracy_mean": round(float(np.mean(spatial_scores["test_accuracy"])), 4),
            "best_params": {k: str(v) for k, v in best_params.items()},
            "test_metrics": test_metrics,
        }
        trained_pipelines[model_name] = fitted_pipe

    best_model_name = max(
        comparison_results.keys(),
        key=lambda m: (
            comparison_results[m]["test_metrics"]["f1_macro"],
            comparison_results[m]["cv_f1_macro_mean"],
        ),
    )
    best_uncalibrated = trained_pipelines[best_model_name]

    # Calibrate selected pipeline and check whether calibration improves Brier score
    calibrated_pipe = CalibratedClassifierCV(best_uncalibrated, method="sigmoid", cv=3)
    calibrated_pipe.fit(X_train, y_train)
    cal_pred = calibrated_pipe.predict(X_test)
    cal_proba = calibrated_pipe.predict_proba(X_test)
    cal_metrics = evaluate_classifier(y_test, cal_pred, cal_proba, RISK_CLASSES)

    uncal_brier = comparison_results[best_model_name]["test_metrics"].get("brier_score_macro") or 1.0
    cal_brier = cal_metrics.get("brier_score_macro") or 1.0
    use_calibrated = (
        cal_brier <= uncal_brier
        and cal_metrics["f1_macro"] >= comparison_results[best_model_name]["test_metrics"]["f1_macro"] - 0.01
    )

    final_model = calibrated_pipe if use_calibrated else best_uncalibrated

    fitted_preprocessor = best_uncalibrated.named_steps["preprocessor"]
    transformed_feature_names = extract_feature_names(fitted_preprocessor)

    model_path = target_dir / "roadguard_risk_model.joblib"
    uncal_path = target_dir / "roadguard_risk_model_uncalibrated.joblib"
    preprocessor_path = target_dir / "roadguard_preprocessor.joblib"
    schema_path = target_dir / "feature_schema.json"
    metadata_path = target_dir / "model_metadata.json"
    eval_path = target_dir / "evaluation_results.json"

    joblib.dump(final_model, model_path)
    joblib.dump(best_uncalibrated, uncal_path)
    joblib.dump(fitted_preprocessor, preprocessor_path)
    joblib.dump({"X_test": X_test.reset_index(drop=True), "y_test": y_test}, target_dir / "test_split_sample.joblib")

    feature_schema = {
        "version": settings.APP_VERSION,
        "input_features": ALL_INPUT_FEATURES,
        "transformed_features": transformed_feature_names,
        "classes": RISK_CLASSES,
        "label_mapping": LABEL_TO_INT,
        "categorical_domains": {
            "road_category": ["National Highway", "State Highway", "Major District Road", "Village Road"],
            "surface_condition": ["Good", "Fair", "Poor", "Damaged"],
            "lighting_status": ["Adequate", "Partial", "None"],
            "signage_quality": ["Good", "Fair", "Inadequate", "Missing"],
            "weather_condition": ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"],
            "traffic_density_level": ["Low", "Moderate", "High"],
        },
    }
    schema_path.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    model_version = f"rg-ml-v2.0-{best_model_name.lower()}"
    metadata = {
        "model_version": model_version,
        "selected_model": best_model_name,
        "probability_calibrated": bool(use_calibrated),
        "calibration_brier_uncalibrated": uncal_brier,
        "calibration_brier_calibrated": cal_brier,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows_total": validation_report.total_rows,
        "dataset_rows_valid": validation_report.valid_rows,
        "duplicates_removed": validation_report.duplicate_rows_removed,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": class_distribution,
        "lightgbm_installed": "LightGBM" in candidates,
        "is_synthetic_development_data": is_synthetic,
        "scientific_disclaimer": (
            "Trained on clearly labelled synthetic development data to validate ML pipeline "
            "engineering (tuning, calibration, PR-AUC, spatial CV). Do NOT interpret metrics as "
            "real-world crash prediction probabilities."
            if is_synthetic
            else "Trained on externally supplied labelled road segment dataset."
        ),
        "validation_report": validation_report.to_dict(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation_payload = {
        "model_version": model_version,
        "selected_model": best_model_name,
        "probability_calibrated": bool(use_calibrated),
        "calibrated_test_metrics": cal_metrics,
        "is_synthetic_development_data": is_synthetic,
        "lightgbm_installed": "LightGBM" in candidates,
        "models": comparison_results,
    }
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    return {
        "model_version": model_version,
        "selected_model": best_model_name,
        "probability_calibrated": bool(use_calibrated),
        "model_path": str(model_path),
        "comparison": comparison_results,
        "class_distribution": class_distribution,
        "is_synthetic_development_data": is_synthetic,
    }


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate_models(), indent=2))
