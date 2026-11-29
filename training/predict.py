"""Chargement et inférence du classifieur de fusion."""
import tempfile
import warnings
from pathlib import Path

import joblib

from training.preprocessing import FEATURES, feature_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "rf_triage.joblib"
FUSION_CSV = PROJECT_ROOT / "data" / "fusion" / "fusion_cases.csv"


def load_model(path=MODEL_PATH):
    """Charge le RF. Si le fichier est illisible (version de scikit-learn différente),
    le modèle est ré-entraîné à l'identique depuis data/fusion/fusion_cases.csv."""
    try:
        return joblib.load(path)
    except Exception as exc:  # pickle incompatible, fichier corrompu...
        if not FUSION_CSV.is_file():
            raise
        warnings.warn(f"Modèle RF illisible ({exc}); ré-entraînement depuis {FUSION_CSV.name}.")
        from training.train_rf import train
        train(FUSION_CSV, model_path=path,
              results_path=Path(tempfile.gettempdir()) / "rf_retrain_evaluation.json")
        return joblib.load(path)


def load_provenance(path=MODEL_PATH) -> str:
    """Texte décrivant l'origine des labels du RF (fichier .meta.json voisin)."""
    import json
    meta = Path(path).with_suffix(".meta.json")
    if meta.is_file():
        try:
            return json.loads(meta.read_text(encoding="utf-8")).get("provenance", "origine inconnue")
        except Exception:
            pass
    return "origine inconnue"


def predict_level(model, features):
    return str(model.predict(feature_matrix([features]))[0])
