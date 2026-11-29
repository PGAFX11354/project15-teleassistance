"""Métriques d'évaluation de la décision d'alerte (RF) et de ses références."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

LABELS = ["NORMAL", "WARNING", "EMERGENCY"]


def safety_metrics(y_true, y_pred) -> dict:
    """Métriques propres à la sécurité des personnes.

    - emergency_recall : part des vraies urgences détectées comme EMERGENCY
    - emergency_precision : part des EMERGENCY annoncées qui en sont réellement
    - missed_emergency_rate : vraies urgences classées NORMAL (cas le plus grave)
    - false_alarm_rate : situations NORMAL qui déclenchent WARNING ou EMERGENCY
    """
    t, p = np.asarray(y_true), np.asarray(y_pred)
    emer, normal = t == "EMERGENCY", t == "NORMAL"
    pred_emer = p == "EMERGENCY"
    return {
        "emergency_recall": float((pred_emer & emer).sum() / max(emer.sum(), 1)),
        "emergency_precision": float((pred_emer & emer).sum() / max(pred_emer.sum(), 1)),
        "missed_emergency_rate": float(((p == "NORMAL") & emer).sum() / max(emer.sum(), 1)),
        "false_alarm_rate": float((p[normal] != "NORMAL").mean()) if normal.any() else float("nan"),
    }


def evaluate_predictions(y_true, y_pred, output_path=None) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS,
                                                 average="weighted", zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        **safety_metrics(y_true, y_pred),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=LABELS,
                                                       output_dict=True, zero_division=0),
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate(model, X, y, output_path=None) -> dict:
    return evaluate_predictions(y, model.predict(X), output_path)
