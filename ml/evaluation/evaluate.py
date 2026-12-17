"""
ROADGUARD AI (Version 1.0) — Model Evaluation & Comparison Metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    labels: List[str],
) -> Dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics on hold-out test data."""
    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(
        precision_score(y_true, y_pred, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_true, y_pred, average="macro", zero_division=0)
    )
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    roc_auc = None
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except Exception:
            roc_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc_ovr_macro": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
        "labels": labels,
        "class_report": report_dict,
    }
