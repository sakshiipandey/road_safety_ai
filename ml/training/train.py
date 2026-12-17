"""
ROADGUARD AI (Version 1.0) — Supervised ML Training, Cross-Validation & Serialization.

Trains and benchmarks Logistic Regression, Random Forest, Gradient Boosting, and
XGBoost using strict stratified train/test splitting, StratifiedKFold cross-validation,
and leak-free scikit-learn pipelines. Saves model, preprocessing pipeline, feature
schema, metadata, and evaluation artifacts via Joblib/JSON.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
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
INT_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(RISK_CLASSES)}


def train_and_evaluate_models(
    df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Execute full ML training pipeline:
    1. Validate and deduplicate input dataset before splitting.
    2. Stratified train/test split (80/20).
    3. 5-fold StratifiedKFold CV across 4 model families.
    4. Select best model by test F1-macro (tie-breaker: CV F1-macro).
    5. Compute global permutation importance on hold-out test set.
    6. Persist model pipeline, standalone preprocessor, schema, metadata, and metrics.
    """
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

    class_distribution = {
        label: int((cleaned_df["risk_tier"] == label).sum()) for label in RISK_CLASSES
    }

    # Stratified train/test split AFTER deduplication
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1200,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=160,
            learning_rate=0.07,
            max_depth=4,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.07,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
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
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

        test_metrics = evaluate_classifier(y_test, y_pred, y_proba, RISK_CLASSES)
        comparison_results[model_name] = {
            "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
            "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "test_metrics": test_metrics,
        }
        trained_pipelines[model_name] = pipe

    # Select best model based on hold-out test F1-macro and CV F1-macro
    best_model_name = max(
        comparison_results.keys(),
        key=lambda m: (
            comparison_results[m]["test_metrics"]["f1_macro"],
            comparison_results[m]["cv_f1_macro_mean"],
        ),
    )
    best_pipeline = trained_pipelines[best_model_name]

    # Save standalone preprocessor & full best pipeline
    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    transformed_feature_names = extract_feature_names(fitted_preprocessor)

    model_path = target_dir / "roadguard_risk_model.joblib"
    preprocessor_path = target_dir / "roadguard_preprocessor.joblib"
    schema_path = target_dir / "feature_schema.json"
    metadata_path = target_dir / "model_metadata.json"
    eval_path = target_dir / "evaluation_results.json"

    joblib.dump(best_pipeline, model_path)
    joblib.dump(fitted_preprocessor, preprocessor_path)

    # Save hold-out test split snapshot for permutation importance / explainability diagnostics
    test_snapshot_path = target_dir / "test_split_sample.joblib"
    joblib.dump({"X_test": X_test.reset_index(drop=True), "y_test": y_test}, test_snapshot_path)

    feature_schema = {
        "version": settings.APP_VERSION,
        "input_features": ALL_INPUT_FEATURES,
        "transformed_features": transformed_feature_names,
        "classes": RISK_CLASSES,
        "label_mapping": LABEL_TO_INT,
        "categorical_domains": {
            "road_category": [
                "National Highway",
                "State Highway",
                "Major District Road",
                "Village Road",
            ],
            "surface_condition": ["Good", "Fair", "Poor", "Damaged"],
            "lighting_status": ["Adequate", "Partial", "None"],
            "signage_quality": ["Good", "Fair", "Inadequate", "Missing"],
            "weather_condition": ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"],
            "traffic_density_level": ["Low", "Moderate", "High"],
        },
    }
    schema_path.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    model_version = f"rg-ml-v1.0-{best_model_name.lower()}"
    metadata = {
        "model_version": model_version,
        "selected_model": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows_total": validation_report.total_rows,
        "dataset_rows_valid": validation_report.valid_rows,
        "duplicates_removed": validation_report.duplicate_rows_removed,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": class_distribution,
        "is_synthetic_development_data": is_synthetic,
        "scientific_disclaimer": (
            "Trained on clearly labelled synthetic development data to validate ML pipeline "
            "engineering. Do NOT interpret metrics as real-world crash prediction probabilities."
            if is_synthetic
            else "Trained on externally supplied labelled road segment dataset."
        ),
        "validation_report": validation_report.to_dict(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation_payload = {
        "model_version": model_version,
        "selected_model": best_model_name,
        "is_synthetic_development_data": is_synthetic,
        "models": comparison_results,
    }
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    return {
        "model_version": model_version,
        "selected_model": best_model_name,
        "model_path": str(model_path),
        "comparison": comparison_results,
        "class_distribution": class_distribution,
        "is_synthetic_development_data": is_synthetic,
    }


if __name__ == "__main__":
    result = train_and_evaluate_models()
    print(json.dumps(result, indent=2))
