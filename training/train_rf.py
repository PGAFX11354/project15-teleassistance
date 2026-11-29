"""Entraîne la décision d'alerte (Random Forest) et l'évalue.

    python -m training.build_fusion_dataset                 # une fois : data/fusion/fusion_cases.csv
    python -m training.train_rf data/fusion/fusion_cases.csv

Colonnes requises : fall_prob, anomaly_score, alert_level (immobile_sec facultative).
Si `subject_id` est présent, l'évaluation sépare les foyers (aucun foyer à la fois en
apprentissage et en test) et une validation croisée groupée à 5 plis est calculée.

Sorties : models/rf_triage.joblib, models/rf_triage.meta.json, results/evaluation.json.
Le RF est comparé à la règle de repli (rules.py) et à un classifieur « majoritaire »
sur exactement le même jeu de test.
"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.evaluation import LABELS, evaluate, evaluate_predictions, safety_metrics
from training.preprocessing import FEATURES
from training.rules import rule_based_level

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROVENANCE = ("simulation selon docs/PROTOCOLE_ANNOTATION.md "
                      "(data/fusion/fusion_cases.csv) — non validé cliniquement")


def _make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced", random_state=42, n_jobs=-1))


def _validate(df):
    required = {"fall_prob", "anomaly_score", "alert_level"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Training CSV missing columns: {', '.join(sorted(missing))}")
    if "immobile_sec" not in df:
        df["immobile_sec"] = 0.0
    if not set(df.alert_level.dropna().unique()).issubset(set(LABELS)):
        raise ValueError(f"alert_level values must be among {LABELS}")
    df = df.dropna(subset=["alert_level"]).copy()
    if df.alert_level.nunique() < 2:
        raise ValueError("At least two alert classes are required for training")
    if len(df) < 8:
        raise ValueError("At least 8 labeled examples are required for a train/test split")
    for feature in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
    if df[list(FEATURES)].isna().any().any():
        raise ValueError("Feature columns must contain numeric, non-missing values")
    for feature in ("fall_prob", "anomaly_score"):
        if not df[feature].between(0, 1).all():
            raise ValueError(f"{feature} values must be in [0, 1]")
    if (df["immobile_sec"] < 0).any():
        raise ValueError("immobile_sec values must be non-negative")
    if (df.alert_level.value_counts() < 2).any():
        raise ValueError("Each observed alert class needs at least two labeled examples")
    return df


def _grouped_cv(model, X, y, groups, n_splits=5) -> dict:
    accs, f1s, recalls, false_alarms = [], [], [], []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if y.iloc[tr].nunique() < y.nunique():
            continue
        fold = clone(model).fit(X.iloc[tr], y.iloc[tr])
        res = evaluate_predictions(y.iloc[te], fold.predict(X.iloc[te]))
        accs.append(res["accuracy"]); f1s.append(res["f1_macro"])
        recalls.append(res["emergency_recall"]); false_alarms.append(res["false_alarm_rate"])
    stat = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v))}
    return {"n_folds": len(accs), "accuracy": stat(accs), "f1_macro": stat(f1s),
            "emergency_recall": stat(recalls), "false_alarm_rate": stat(false_alarms)}


def train(csv_path, model_path=None, results_path=None, provenance=None):
    df = _validate(pd.read_csv(csv_path))
    X, y = df[list(FEATURES)], df.alert_level

    cv = None
    if "subject_id" in df.columns:
        if df["subject_id"].isna().any():
            raise ValueError("subject_id must be non-missing when the column is supplied")
        if df["subject_id"].nunique() < 2:
            raise ValueError("subject_id must identify at least two people for grouped evaluation")
        split = GroupShuffleSplit(n_splits=50, test_size=.25, random_state=42)
        chosen = None
        for train_idx, test_idx in split.split(X, y, groups=df["subject_id"]):
            if y.iloc[train_idx].nunique() == y.nunique() and y.iloc[test_idx].nunique() == y.nunique():
                chosen = (train_idx, test_idx)
                break
        if chosen is None:
            raise ValueError("Could not create a subject-disjoint split containing every alert class on both sides")
        train_idx, test_idx = chosen
        Xtr, Xte, ytr, yte = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
        split_description = "grouped_by_subject_id"
        if df["subject_id"].nunique() >= 5:
            cv = _grouped_cv(_make_model(), X, y, df["subject_id"])
    else:
        test_fraction = max(.25, y.nunique() / len(y))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_fraction, random_state=42, stratify=y)
        split_description = "random_stratified_no_subject_id"
    if ytr.nunique() < 2:
        raise ValueError("The training split contains fewer than two classes; add more labeled examples")

    model = _make_model().fit(Xtr, ytr)
    metrics = evaluate(model, Xte, yte)

    rule_pred = [rule_based_level(*row) for row in Xte[list(FEATURES)].itertuples(index=False, name=None)]
    majority = ytr.value_counts().idxmax()
    metrics["baselines"] = {
        "rule_based_fallback": evaluate_predictions(yte, rule_pred),
        "majority_class": {"class": str(majority),
                           **evaluate_predictions(yte, [majority] * len(yte))},
    }
    metrics.update({
        "split": split_description,
        "train_examples": int(len(Xtr)), "test_examples": int(len(Xte)),
        "train_class_counts": {str(k): int(v) for k, v in ytr.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in yte.value_counts().items()},
        "grouped_cv_5_folds": cv,
        "feature_importance": dict(zip(FEATURES, map(float, model[-1].feature_importances_))),
    })

    out = Path(model_path or PROJECT_ROOT / "models/rf_triage.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    meta = {"provenance": provenance or DEFAULT_PROVENANCE, "features": list(FEATURES),
            "labels": LABELS, "n_examples": int(len(df)), "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(), "csv": str(csv_path)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_file = Path(results_path or PROJECT_ROOT / "results/evaluation.json")
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    b = metrics["baselines"]["rule_based_fallback"]
    print(f"Modèle enregistré : {out}\nSplit : {split_description} ({len(Xtr)} apprentissage / {len(Xte)} test)")
    print(f"RF       : accuracy {metrics['accuracy']:.3f} | F1 macro {metrics['f1_macro']:.3f} | "
          f"rappel urgences {metrics['emergency_recall']:.3f} | fausses alarmes {metrics['false_alarm_rate']:.3f}")
    print(f"Règle    : accuracy {b['accuracy']:.3f} | F1 macro {b['f1_macro']:.3f} | "
          f"rappel urgences {b['emergency_recall']:.3f} | fausses alarmes {b['false_alarm_rate']:.3f}")
    if cv:
        print(f"CV groupée ({cv['n_folds']} plis) : accuracy {cv['accuracy']['mean']:.3f} ± {cv['accuracy']['std']:.3f}")
    print("Importance des variables :", {k: round(v, 3) for k, v in metrics["feature_importance"].items()})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="CSV d'exemples appariés (fall_prob, anomaly_score, immobile_sec, alert_level, subject_id)")
    parser.add_argument("--model")
    parser.add_argument("--results")
    parser.add_argument("--provenance", help="texte décrivant l'origine des labels (affiché dans l'application)")
    args = parser.parse_args()
    train(args.csv, args.model, args.results, args.provenance)
