"""
ROADGUARD AI (Version 1.0) — Explainable AI (XAI) & Risk Transparency Engine.

Provides:
- Global feature importance & permutation importance (hold-out test split)
- Local per-prediction factor attribution (SHAP when available, plus model-agnostic
  baseline-perturbation feature attribution fallback)
- Missing-input tracking, data completeness scoring, and explicit limitations
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import settings
from ml.feature_engineering.features import ALL_INPUT_FEATURES

NEUTRAL_REFERENCE: Dict[str, Any] = {
    "road_category": "State Highway",
    "surface_condition": "Good",
    "road_width_m": 7.5,
    "curvature_index": 0.15,
    "intersection_density": 1.0,
    "gradient_pct": 1.5,
    "lighting_status": "Adequate",
    "signage_quality": "Good",
    "rainfall_mm_hr": 0.0,
    "temperature_c": 26.0,
    "humidity_pct": 55.0,
    "wind_speed_kmh": 10.0,
    "visibility_m": 6000.0,
    "weather_condition": "Clear",
    "posted_speed_kmh": 60,
    "traffic_density_level": "Low",
    "nearby_hazards_count": 0,
    "historical_incident_count": 0,
}

FEATURE_LABELS: Dict[str, str] = {
    "road_category": "Road Category",
    "surface_condition": "Road Surface Condition",
    "road_width_m": "Road Width (m)",
    "curvature_index": "Road Curvature Index",
    "intersection_density": "Intersection Density",
    "gradient_pct": "Road Gradient (%)",
    "lighting_status": "Road Lighting",
    "signage_quality": "Signage Quality",
    "rainfall_mm_hr": "Rainfall Intensity (mm/hr)",
    "temperature_c": "Ambient Temperature (C)",
    "humidity_pct": "Relative Humidity (%)",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "visibility_m": "Visibility Distance (m)",
    "weather_condition": "Weather Condition",
    "posted_speed_kmh": "Posted Speed Limit (km/h)",
    "traffic_density_level": "Traffic Density Observation",
    "nearby_hazards_count": "Nearby Reported Hazards",
    "historical_incident_count": "Historical Incident Evidence",
}


class RiskExplainer:
    """Global and local explainability engine for ROADGUARD AI risk models."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.ML_MODELS_DIR

    def _load_pipeline(self):
        model_path = self.models_dir / "roadguard_risk_model.joblib"
        if not model_path.exists():
            return None
        return joblib.load(model_path)

    def get_global_feature_importance(self, top_k: int = 12) -> Dict[str, Any]:
        """Compute native model importance and hold-out permutation importance."""
        pipe = self._load_pipeline()
        if pipe is None:
            return {"available": False, "reason": "Trained ML model not found."}

        test_snap = self.models_dir / "test_split_sample.joblib"
        perm_items: List[Dict[str, Any]] = []
        if test_snap.exists():
            data = joblib.load(test_snap)
            X_test = data["X_test"]
            y_test = data["y_test"]
            perm = permutation_importance(
                pipe,
                X_test,
                y_test,
                n_repeats=5,
                random_state=42,
                scoring="f1_macro",
                n_jobs=1,
            )
            for idx, col in enumerate(X_test.columns):
                perm_items.append(
                    {
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "importance_mean": round(float(perm.importances_mean[idx]), 4),
                        "importance_std": round(float(perm.importances_std[idx]), 4),
                    }
                )
            perm_items.sort(key=lambda d: d["importance_mean"], reverse=True)

        # Native transformed feature importances aggregated if available
        clf = pipe.named_steps["classifier"]
        native_items: List[Dict[str, Any]] = []
        try:
            from ml.preprocessing.pipeline import extract_feature_names

            names = extract_feature_names(pipe.named_steps["preprocessor"])
            if hasattr(clf, "feature_importances_"):
                vals = clf.feature_importances_
            elif hasattr(clf, "coef_"):
                vals = np.mean(np.abs(clf.coef_), axis=0)
            else:
                vals = np.zeros(len(names))

            for name, val in zip(names, vals):
                native_items.append(
                    {"transformed_feature": name, "importance": round(float(val), 4)}
                )
            native_items.sort(key=lambda d: d["importance"], reverse=True)
        except Exception:
            native_items = []

        return {
            "available": True,
            "permutation_importance": perm_items[:top_k],
            "native_importance": native_items[:top_k],
        }

    def explain_instance(
        self,
        features: Dict[str, Any],
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Produce local explanation for a single road segment input:
        - Missing features & completeness %
        - Feature-level directional impact on High-risk probability
        - SHAP integration when installed, else neutral-baseline perturbation attribution
        """
        missing_features: List[str] = []
        for col in ALL_INPUT_FEATURES:
            val = features.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                missing_features.append(col)

        completeness_pct = round(
            ((len(ALL_INPUT_FEATURES) - len(missing_features)) / len(ALL_INPUT_FEATURES))
            * 100.0,
            1,
        )

        pipe = self._load_pipeline()
        if pipe is None:
            return {
                "method": "unavailable",
                "completeness_pct": completeness_pct,
                "missing_features": [FEATURE_LABELS.get(c, c) for c in missing_features],
                "contributions": [],
                "limitations": [
                    "Supervised ML artifact not yet trained; rule-based attribution applies."
                ],
            }

        row_dict = {
            col: (
                features.get(col)
                if features.get(col) not in (None, "")
                else NEUTRAL_REFERENCE.get(col)
            )
            for col in ALL_INPUT_FEATURES
        }
        row_df = pd.DataFrame([row_dict])

        # Expected class index 2 ("High"); fallback to last class
        proba_vec = pipe.predict_proba(row_df)[0]
        high_idx = min(2, len(proba_vec) - 1)
        pred_high_prob = float(proba_vec[high_idx])

        shap_used = False
        contributions: List[Dict[str, Any]] = []

        # Attempt SHAP if installed in deployment environment
        try:
            import shap  # type: ignore

            preprocessor = pipe.named_steps["preprocessor"]
            clf = pipe.named_steps["classifier"]
            X_trans = preprocessor.transform(row_df)
            if hasattr(clf, "feature_importances_"):
                explainer = shap.TreeExplainer(clf)
                shap_vals = explainer.shap_values(X_trans)
                if isinstance(shap_vals, list):
                    vec = np.asarray(shap_vals[high_idx]).flatten()
                elif np.ndim(shap_vals) == 3:
                    vec = shap_vals[0, :, high_idx]
                else:
                    vec = np.asarray(shap_vals).flatten()

                from ml.preprocessing.pipeline import extract_feature_names

                t_names = extract_feature_names(preprocessor)
                # Map transformed feature names back to original base features
                agg: Dict[str, float] = {f: 0.0 for f in ALL_INPUT_FEATURES}
                for t_name, sval in zip(t_names, vec):
                    matched = next(
                        (f for f in ALL_INPUT_FEATURES if t_name.startswith(f)), None
                    )
                    if matched:
                        agg[matched] += float(sval)
                for f, sval in agg.items():
                    contributions.append(
                        {
                            "feature": f,
                            "label": FEATURE_LABELS.get(f, f),
                            "value": features.get(f, "Missing (imputed)"),
                            "impact": round(sval, 4),
                            "direction": (
                                "Increases Risk"
                                if sval > 0.01
                                else ("Reduces Risk" if sval < -0.01 else "Neutral")
                            ),
                        }
                    )
                shap_used = True
        except Exception:
            shap_used = False

        if not shap_used:
            # Model-agnostic neutral-baseline leave-one-feature-out sensitivity
            for col in ALL_INPUT_FEATURES:
                if col in missing_features:
                    continue
                perturbed = row_dict.copy()
                perturbed[col] = NEUTRAL_REFERENCE[col]
                p_df = pd.DataFrame([perturbed])
                p_high = float(pipe.predict_proba(p_df)[0][high_idx])
                delta = pred_high_prob - p_high
                contributions.append(
                    {
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "value": features.get(col),
                        "impact": round(delta, 4),
                        "direction": (
                            "Increases Risk"
                            if delta > 0.01
                            else ("Reduces Risk" if delta < -0.01 else "Neutral")
                        ),
                    }
                )

        contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
        increasing = [c for c in contributions if c["impact"] > 0.01]

        limitations = [
            "Supervised ML outputs reflect patterns learned on synthetic development benchmarks unless retrained on verified corridor crash logs.",
            "Missing field attributes are imputed to neutral/median defaults, which lowers assessment certainty.",
        ]
        if missing_features:
            limitations.append(
                f"{len(missing_features)} attribute(s) were missing and imputed: "
                + ", ".join(FEATURE_LABELS.get(c, c) for c in missing_features)
                + "."
            )

        return {
            "method": "SHAP TreeExplainer" if shap_used else "Neutral-Baseline Sensitivity Attribution",
            "completeness_pct": completeness_pct,
            "missing_features": [FEATURE_LABELS.get(c, c) for c in missing_features],
            "high_risk_probability": round(pred_high_prob, 4),
            "contributions": contributions[:top_k],
            "top_risk_drivers": increasing[:5],
            "limitations": limitations,
        }
