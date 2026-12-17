"""
ROADGUARD AI (Version 1.0) — Supervised ML Inference & Model Monitoring.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from config import settings
from ml.explainability.explainer import RiskExplainer
from ml.feature_engineering.features import ALL_INPUT_FEATURES


class MLRiskPredictor:
    """
    Loads serialized Joblib model & metadata, produces predictions with uncertainty
    metrics, and logs prediction inputs/outputs for drift monitoring without treating
    unverified feedback as ground truth.
    """

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.ML_MODELS_DIR
        self._pipeline = None
        self._metadata: Dict[str, Any] = {}
        self._schema: Dict[str, Any] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        model_path = self.models_dir / "roadguard_risk_model.joblib"
        meta_path = self.models_dir / "model_metadata.json"
        schema_path = self.models_dir / "feature_schema.json"

        if model_path.exists():
            self._pipeline = joblib.load(model_path)
        if meta_path.exists():
            self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if schema_path.exists():
            self._schema = json.loads(schema_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None

    def get_metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def get_evaluation_results(self) -> Dict[str, Any]:
        eval_path = self.models_dir / "evaluation_results.json"
        if not eval_path.exists():
            return {}
        return json.loads(eval_path.read_text(encoding="utf-8"))

    def predict(
        self,
        features: Dict[str, Any],
        segment_id: Optional[str] = None,
        log_prediction: bool = True,
    ) -> Dict[str, Any]:
        """Run supervised ML prediction + local explainability + monitoring log."""
        if not self.is_ready:
            return {
                "available": False,
                "reason": "ML model artifacts not trained yet. Run training pipeline first.",
            }

        row = {col: features.get(col, np.nan) for col in ALL_INPUT_FEATURES}
        df = pd.DataFrame([row])

        classes = self._schema.get("classes", ["Low", "Medium", "High"])
        pred_idx = int(self._pipeline.predict(df)[0])
        predicted_tier = classes[pred_idx] if pred_idx < len(classes) else "Medium"

        proba_vec = self._pipeline.predict_proba(df)[0]
        class_probabilities = {
            cls: round(float(prob), 4) for cls, prob in zip(classes, proba_vec)
        }
        max_prob = float(np.max(proba_vec))

        # Normalized Shannon entropy as prediction uncertainty indicator
        eps = 1e-12
        entropy = -float(np.sum(proba_vec * np.log(np.clip(proba_vec, eps, 1.0))))
        max_entropy = float(np.log(max(len(classes), 2)))
        uncertainty = round(entropy / max_entropy, 4)

        explainer = RiskExplainer(models_dir=self.models_dir)
        explanation = explainer.explain_instance(features)

        result = {
            "available": True,
            "segment_id": segment_id,
            "predicted_risk_tier": predicted_tier,
            "class_probabilities": class_probabilities,
            "model_confidence": round(max_prob, 4),
            "prediction_uncertainty": uncertainty,
            "model_version": self._metadata.get("model_version", "rg-ml-v1.0"),
            "selected_model": self._metadata.get("selected_model", "Unknown"),
            "is_synthetic_development_data": self._metadata.get(
                "is_synthetic_development_data", True
            ),
            "data_completeness_pct": explanation["completeness_pct"],
            "explanation": explanation,
            "disclaimer": (
                "ML prediction is a decision-support estimate trained on synthetic "
                "development data unless retrained on verified local corridor data."
            ),
        }

        if log_prediction:
            self._append_monitoring_log(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "segment_id": segment_id,
                    "model_version": result["model_version"],
                    "predicted_risk_tier": predicted_tier,
                    "class_probabilities": class_probabilities,
                    "data_completeness_pct": explanation["completeness_pct"],
                    "inputs": {k: (None if pd.isna(v) else v) for k, v in row.items()},
                    "verified_ground_truth": None,  # Never auto-label unverified feedback
                }
            )

        return result

    def _append_monitoring_log(self, entry: Dict[str, Any]) -> None:
        try:
            settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
            with settings.MODEL_MONITOR_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except Exception:
            pass
