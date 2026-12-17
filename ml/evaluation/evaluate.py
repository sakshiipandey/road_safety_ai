"""
ROADGUARD AI 2.0 — Model Evaluation, Calibration & Multi-Class Metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    labels: List[str],
) -> Dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics including ROC-AUC, PR-AUC, and Brier score."""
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
    pr_auc = None
    multiclass_brier = None

    if y_proba is not None and len(np.unique(y_true)) > 1:
        n_classes = len(labels)
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        try:
            roc_auc = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except Exception:
            roc_auc = None

        try:
            pr_scores = []
            for c_idx in range(n_classes):
                if y_bin[:, c_idx].sum() > 0:
                    pr_scores.append(
                        average_precision_score(y_bin[:, c_idx], y_proba[:, c_idx])
                    )
            if pr_scores:
                pr_auc = float(np.mean(pr_scores))
        except Exception:
            pr_auc = None

        try:
            briers = [
                brier_score_loss(y_bin[:, c_idx], y_proba[:, c_idx])
                for c_idx in range(n_classes)
            ]
            multiclass_brier = float(np.mean(briers))
        except Exception:
            multiclass_brier = None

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
        "pr_auc_macro": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score_macro": (
            round(multiclass_brier, 4) if multiclass_brier is not None else None
        ),
        "confusion_matrix": cm,
        "labels": labels,
        "class_report": report_dict,
    }
