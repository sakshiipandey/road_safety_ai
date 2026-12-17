"""
ROADGUARD AI 2.0 — Explainable AI (XAI) & Risk Transparency Engine.

Provides:
- Global SHAP-compatible importance + hold-out Permutation Importance
- Local Shapley / SHAP attribution (uses `shap` when installed; otherwise exact
  analytical Linear Shapley or perturbation Shapley over the uncalibrated estimator)
- Safe-baseline feature comparison & natural-language "WHY is this road risky?" summary
- Missing-input tracking, data completeness scoring, and explicit limitations
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from config import settings
from ml.feature_engineering.features import ALL_INPUT_FEATURES

NEUTRAL_REFERENCE: Dict[str, Any] = {
    "road_category": "State Highway",
    "surface_condition": "Good",
    "road_width_m": 8.0,
    "curvature_index": 0.12,
    "intersection_density": 1.0,
    "gradient_pct": 1.2,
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
    """Global and local explainability engine for ROADGUARD AI 2.0 risk models."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.ML_MODELS_DIR

    def _load_pipeline(self, prefer_uncalibrated: bool = False):
        if prefer_uncalibrated:
            uncal = self.models_dir / "roadguard_risk_model_uncalibrated.joblib"
            if uncal.exists():
                return joblib.load(uncal)
        model_path = self.models_dir / "roadguard_risk_model.joblib"
        if not model_path.exists():
            return None
        return joblib.load(model_path)

    def get_global_feature_importance(self, top_k: int = 12) -> Dict[str, Any]:
        """Compute hold-out permutation importance and global SHAP-style feature impact."""
        pipe = self._load_pipeline(prefer_uncalibrated=False)
        uncal_pipe = self._load_pipeline(prefer_uncalibrated=True)
        if pipe is None:
            return {"available": False, "reason": "Trained ML model not found."}

        test_snap = self.models_dir / "test_split_sample.joblib"
        perm_items: List[Dict[str, Any]] = []
        global_shap_items: List[Dict[str, Any]] = []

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

            # Global Shapley / mean |attribution| over hold-out sample
            if uncal_pipe is not None and hasattr(uncal_pipe, "named_steps"):
                sample_df = X_test.head(min(80, len(X_test)))
                global_shap_items = self._compute_global_mean_shap(uncal_pipe, sample_df)

        native_items: List[Dict[str, Any]] = []
        try:
            if uncal_pipe is not None and hasattr(uncal_pipe, "named_steps"):
                from ml.preprocessing.pipeline import extract_feature_names

                clf = uncal_pipe.named_steps["classifier"]
                names = extract_feature_names(uncal_pipe.named_steps["preprocessor"])
                if hasattr(clf, "feature_importances_"):
                    vals = clf.feature_importances_
                elif hasattr(clf, "coef_"):
                    vals = np.mean(np.abs(clf.coef_), axis=0)
                else:
                    vals = np.zeros(len(names))
                for name, val in zip(names, vals):
                    native_items.append({"transformed_feature": name, "importance": round(float(val), 4)})
                native_items.sort(key=lambda d: d["importance"], reverse=True)
        except Exception:
            native_items = []

        return {
            "available": True,
            "permutation_importance": perm_items[:top_k],
            "global_shap_importance": global_shap_items[:top_k],
            "native_importance": native_items[:top_k],
        }

    def _compute_global_mean_shap(self, uncal_pipe, sample_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Compute global mean |Shapley value| across sample rows."""
        try:
            pre = uncal_pipe.named_steps["preprocessor"]
            clf = uncal_pipe.named_steps["classifier"]
            X_trans = pre.transform(sample_df)
            from ml.preprocessing.pipeline import extract_feature_names

            t_names = extract_feature_names(pre)
            high_idx = 2

            if hasattr(clf, "coef_"):
                mean_vec = np.mean(X_trans, axis=0)
                coef_vec = clf.coef_[min(high_idx, len(clf.coef_) - 1)]
                shap_mat = (X_trans - mean_vec) * coef_vec
            elif hasattr(clf, "feature_importances_"):
                import shap  # type: ignore

                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(X_trans)
                if isinstance(sv, list):
                    shap_mat = np.asarray(sv[min(high_idx, len(sv) - 1)])
                elif np.ndim(sv) == 3:
                    shap_mat = sv[:, :, min(high_idx, sv.shape[2] - 1)]
                else:
                    shap_mat = np.asarray(sv)
            else:
                return []

            mean_abs = np.mean(np.abs(shap_mat), axis=0)
            agg: Dict[str, float] = {f: 0.0 for f in ALL_INPUT_FEATURES}
            for t_name, val in zip(t_names, mean_abs):
                matched = next((f for f in ALL_INPUT_FEATURES if t_name.startswith(f)), None)
                if matched:
                    agg[matched] += float(val)
            items = [
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f),
                    "mean_abs_shap": round(v, 4),
                }
                for f, v in agg.items()
            ]
            items.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
            return items
        except Exception:
            return []

    def explain_instance(
        self,
        features: Dict[str, Any],
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Produce comprehensive local XAI explanation:
        - Missing features & completeness %
        - SHAP / exact Linear Shapley / sensitivity attribution
        - Risk factor comparison vs safe-corridor baseline
        - Natural-language "WHY is this road considered risky?" summary
        """
        missing_features: List[str] = []
        for col in ALL_INPUT_FEATURES:
            val = features.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                missing_features.append(col)

        completeness_pct = round(
            ((len(ALL_INPUT_FEATURES) - len(missing_features)) / len(ALL_INPUT_FEATURES)) * 100.0,
            1,
        )

        pipe = self._load_pipeline(prefer_uncalibrated=False)
        uncal_pipe = self._load_pipeline(prefer_uncalibrated=True)
        if pipe is None:
            return {
                "method": "unavailable",
                "completeness_pct": completeness_pct,
                "missing_features": [FEATURE_LABELS.get(c, c) for c in missing_features],
                "contributions": [],
                "top_risk_drivers": [],
                "baseline_comparison": [],
                "why_risky_summary": "Supervised ML artifact not available; consult rule-based breakdown.",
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
        ref_df = pd.DataFrame([NEUTRAL_REFERENCE])

        proba_vec = pipe.predict_proba(row_df)[0]
        high_idx = min(2, len(proba_vec) - 1)
        pred_high_prob = float(proba_vec[high_idx])

        method_used = "Baseline Perturbation Attribution"
        contributions: List[Dict[str, Any]] = []

        # 1. Try installed `shap` library first
        shap_done = False
        if uncal_pipe is not None and hasattr(uncal_pipe, "named_steps"):
            pre = uncal_pipe.named_steps["preprocessor"]
            clf = uncal_pipe.named_steps["classifier"]
            X_trans = pre.transform(row_df)
            X_ref_trans = pre.transform(ref_df)
            from ml.preprocessing.pipeline import extract_feature_names

            t_names = extract_feature_names(pre)

            try:
                import shap  # type: ignore

                if hasattr(clf, "feature_importances_"):
                    explainer = shap.TreeExplainer(clf)
                    sv = explainer.shap_values(X_trans)
                elif hasattr(clf, "coef_"):
                    explainer = shap.LinearExplainer(clf, X_ref_trans)
                    sv = explainer.shap_values(X_trans)
                else:
                    sv = None

                if sv is not None:
                    if isinstance(sv, list):
                        vec = np.asarray(sv[high_idx]).flatten()
                    elif np.ndim(sv) == 3:
                        vec = sv[0, :, high_idx]
                    else:
                        vec = np.asarray(sv).flatten()
                    contributions = self._aggregate_transformed_attributions(
                        t_names, vec, features
                    )
                    method_used = "SHAP Explainer"
                    shap_done = True
            except Exception:
                shap_done = False

            # 2. Exact analytical Linear Shapley (log-odds contribution vs safe reference)
            if not shap_done and hasattr(clf, "coef_"):
                coef_vec = clf.coef_[min(high_idx, len(clf.coef_) - 1)]
                delta_x = (X_trans[0] - X_ref_trans[0]) * coef_vec
                contributions = self._aggregate_transformed_attributions(
                    t_names, delta_x, features
                )
                method_used = "Exact Linear Shapley (Log-Odds vs Safe Baseline)"
                shap_done = True

        # 3. Model-agnostic neutral-baseline perturbation fallback
        if not shap_done:
            for col in ALL_INPUT_FEATURES:
                if col in missing_features:
                    continue
                perturbed = row_dict.copy()
                perturbed[col] = NEUTRAL_REFERENCE[col]
                p_high = float(pipe.predict_proba(pd.DataFrame([perturbed]))[0][high_idx])
                delta = pred_high_prob - p_high
                contributions.append(
                    {
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "value": features.get(col),
                        "safe_baseline": NEUTRAL_REFERENCE.get(col),
                        "impact": round(delta, 4),
                        "direction": (
                            "Increases Risk"
                            if delta > 0.01
                            else ("Reduces Risk" if delta < -0.01 else "Neutral")
                        ),
                    }
                )
            method_used = "Model-Agnostic Baseline Perturbation Attribution"

        contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
        increasing = [c for c in contributions if c["impact"] > 0.01]

        baseline_comparison = [
            {
                "Factor": c["label"],
                "Observed Value": str(c["value"]),
                "Safe Baseline": str(NEUTRAL_REFERENCE.get(c["feature"], "-")),
                "Attribution": c["impact"],
                "Effect": c["direction"],
            }
            for c in contributions[:top_k]
        ]

        if increasing:
            driver_phrases = [
                f"{d['label']} ({d['value']})" for d in increasing[:4]
            ]
            why_summary = (
                "Elevated risk is primarily driven by "
                + ", ".join(driver_phrases)
                + f" compared against a standard safe highway baseline ({method_used})."
            )
        else:
            why_summary = (
                "Observed attributes remain close to or safer than the standard highway reference baseline."
            )

        limitations = [
            "Supervised ML outputs reflect patterns learned on clearly labelled synthetic development benchmarks unless retrained on verified corridor crash logs.",
            "Missing field attributes are imputed to neutral/median defaults, which lowers assessment certainty.",
        ]
        if missing_features:
            limitations.append(
                f"{len(missing_features)} attribute(s) were missing and imputed: "
                + ", ".join(FEATURE_LABELS.get(c, c) for c in missing_features)
                + "."
            )

        return {
            "method": method_used,
            "completeness_pct": completeness_pct,
            "missing_features": [FEATURE_LABELS.get(c, c) for c in missing_features],
            "high_risk_probability": round(pred_high_prob, 4),
            "contributions": contributions[:top_k],
            "top_risk_drivers": increasing[:5],
            "baseline_comparison": baseline_comparison,
            "why_risky_summary": why_summary,
            "limitations": limitations,
        }

    @staticmethod
    def _aggregate_transformed_attributions(
        t_names: List[str],
        vec: np.ndarray,
        features: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        agg: Dict[str, float] = {f: 0.0 for f in ALL_INPUT_FEATURES}
        for t_name, val in zip(t_names, vec):
            matched = next((f for f in ALL_INPUT_FEATURES if t_name.startswith(f)), None)
            if matched:
                agg[matched] += float(val)
        items: List[Dict[str, Any]] = []
        for f, sval in agg.items():
            items.append(
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f),
                    "value": features.get(f, "Missing (imputed)"),
                    "safe_baseline": NEUTRAL_REFERENCE.get(f),
                    "impact": round(sval, 4),
                    "direction": (
                        "Increases Risk"
                        if sval > 0.01
                        else ("Reduces Risk" if sval < -0.01 else "Neutral")
                    ),
                }
            )
        return items
