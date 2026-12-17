"""
ROADGUARD AI 2.0 — Supervised Accident Severity Predictor.

Predicts conditional crash outcome severity (`Minor`, `Serious`, `Fatal`)
separate from infrastructure/accident risk likelihood.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from config import settings
from ml.training.train_severity import SEVERITY_CLASSES, SEVERITY_FEATURES

SEVERITY_FEATURE_LABELS: Dict[str, str] = {
    "road_category": "Road Category",
    "weather_condition": "Weather Condition",
    "lighting_condition": "Lighting Condition",
    "road_surface": "Road Surface State",
    "posted_speed_kmh": "Posted Speed Limit (km/h)",
    "vehicle_speed_kmh": "Vehicle Speed (km/h)",
    "curvature_index": "Curvature Index",
    "visibility_m": "Visibility (m)",
    "vehicles_involved": "Vehicles Involved",
    "heavy_vehicle_involved": "Heavy Vehicle Involved",
    "vulnerable_road_user_involved": "Pedestrian / Two-Wheeler Involved",
    "junction_proximity": "Near Junction",
    "emergency_response_delay_min": "EMS Response Delay (min)",
}


class SeverityPredictor:
    """Loads calibrated Accident Severity model and produces explained severity estimates."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or settings.ML_MODELS_DIR
        self._model = None
        self._metadata: Dict[str, Any] = {}
        self._eval: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        model_path = self.models_dir / "roadguard_severity_model.joblib"
        meta_path = self.models_dir / "severity_metadata.json"
        eval_path = self.models_dir / "severity_evaluation.json"
        if model_path.exists():
            self._model = joblib.load(model_path)
        if meta_path.exists():
            self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if eval_path.exists():
            self._eval = json.loads(eval_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def get_metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def get_evaluation(self) -> Dict[str, Any]:
        return dict(self._eval)

    def predict(self, context: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_ready:
            return {"available": False, "reason": "Severity model not trained yet."}

        row = {col: context.get(col, np.nan) for col in SEVERITY_FEATURES}
        df = pd.DataFrame([row])
        classes = self._metadata.get("classes", SEVERITY_CLASSES)

        pred_idx = int(self._model.predict(df)[0])
        predicted_severity = classes[pred_idx] if pred_idx < len(classes) else "Serious"
        probs = self._model.predict_proba(df)[0]
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        confidence = round(float(np.max(probs)), 4)

        # Sensitivity attribution on Fatal/Serious probability
        fatal_idx = len(classes) - 1
        base_fatal = float(probs[fatal_idx])
        safe_ref = {
            "road_category": "State Highway",
            "weather_condition": "Clear",
            "lighting_condition": "Daylight",
            "road_surface": "Dry",
            "posted_speed_kmh": 60,
            "vehicle_speed_kmh": 50.0,
            "curvature_index": 0.15,
            "visibility_m": 6000.0,
            "vehicles_involved": 1,
            "heavy_vehicle_involved": 0,
            "vulnerable_road_user_involved": 0,
            "junction_proximity": 0,
            "emergency_response_delay_min": 10.0,
        }
        drivers = []
        for col in SEVERITY_FEATURES:
            if col not in context or context.get(col) is None:
                continue
            p_row = dict(row)
            p_row[col] = safe_ref[col]
            p_fatal = float(self._model.predict_proba(pd.DataFrame([p_row]))[0][fatal_idx])
            delta = round(base_fatal - p_fatal, 4)
            drivers.append(
                {
                    "feature": col,
                    "label": SEVERITY_FEATURE_LABELS.get(col, col),
                    "observed_value": context.get(col),
                    "fatal_prob_impact": delta,
                }
            )
        drivers.sort(key=lambda d: abs(d["fatal_prob_impact"]), reverse=True)

        return {
            "available": True,
            "predicted_severity": predicted_severity,
            "class_probabilities": prob_map,
            "confidence": confidence,
            "probability_calibrated": self._metadata.get("probability_calibrated", False),
            "model_version": self._metadata.get("model_version", "rg-sev-v2.0"),
            "selected_model": self._metadata.get("selected_model", "Unknown"),
            "top_contributing_features": drivers[:6],
            "is_synthetic_development_data": self._metadata.get("is_synthetic_development_data", True),
            "limitations": [
                "Severity prediction estimates conditional outcome severity (Minor/Serious/Fatal) if a crash occurs — do NOT confuse with crash likelihood.",
                "Trained on synthetic development collision benchmark data unless retrained on verified state police/MoRTH trauma records.",
            ],
        }
