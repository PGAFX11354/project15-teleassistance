"""Adaptateur : sorties du CNN et du GRU -> niveau d'alerte final.

Utilise le Random Forest entraîné s'il est disponible ; sinon la règle de repli
(rules.py), explicitement signalée dans la clé « method » de la réponse.
"""
from pathlib import Path

from training.predict import MODEL_PATH, load_model, load_provenance, predict_level
from training.preprocessing import prepare_features
from training.rules import rule_based_level

_model = None


def decide(vision_out: dict, routine_out: dict, context: dict | None = None,
           model_path=MODEL_PATH, allow_rule_fallback=True) -> dict:
    """Retourne NORMAL / WARNING / EMERGENCY avec la provenance de la décision."""
    global _model
    x = prepare_features(vision_out, routine_out, context)
    path = Path(model_path)
    provenance = None
    if path.exists():
        if _model is None or getattr(_model, "_fusion_path", None) != str(path):
            _model = load_model(path)
            _model._fusion_path = str(path)
        level, method = predict_level(_model, x), "random_forest"
        provenance = load_provenance(path)
    elif allow_rule_fallback:
        level = rule_based_level(x["fall_prob"], x["anomaly_score"], x["immobile_sec"])
        method = "rule_based_fallback"
    else:
        raise FileNotFoundError(f"No trained fusion model at {path}; train it or enable fallback")
    return {"agent": "RandomForestFusion", "alert_level": level, "method": method,
            "provenance": provenance, "features": x,
            "reason": f"chute={x['fall_prob']:.2f}, anomalie={x['anomaly_score']:.2f}, immobile={x['immobile_sec']:.0f}s"}
