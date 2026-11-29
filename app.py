"""Démonstration Streamlit : CNN (vision) + GRU (routine) + Random Forest (décision d'alerte).

Lancement (depuis ce dossier) :  streamlit run app.py

Rien n'est connecté à des capteurs réels ni à un service d'urgence : la routine est
simulée, l'immobilité est saisie à la main, aucune alerte n'est envoyée.
"""
from pathlib import Path

import streamlit as st
from PIL import Image

from agents.alert_agent import AlertAgent
from agents.routine_agent import RoutineAgent
from agents.routine_sim import SCENARIOS
from agents.vision_agent import VisionAgent

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

POSTURE_FR = {"Fallen": "Chute probable", "Normal": "Posture normale"}
ROUTINE_FR = {"Normal Routine": "Routine normale", "Unusual Inactivity": "Inactivité inhabituelle",
              "Unusual Activity": "Activité inhabituelle"}
LEVEL_FR = {"NORMAL": "NORMAL — aucune action", "WARNING": "VIGILANCE — prévenir un proche",
            "EMERGENCY": "URGENCE — contacter les secours"}
MODE_IMAGE, MODE_MANUEL = "Image (CNN)", "Valeur manuelle (sans image)"

st.set_page_config(page_title="Projet 15 — Téléassistance", layout="wide")
st.title("Projet 15 : Téléassistance & détection de chutes")
st.caption("Démonstration locale. Routine simulée, immobilité saisie à la main : "
           "aucun capteur ni service de secours n'est connecté, aucune alerte réelle n'est envoyée.")


@st.cache_resource
def load_vision():
    return VisionAgent.from_models_dir(MODELS)


@st.cache_resource
def load_routine():
    return RoutineAgent(str(MODELS / "rnn_routine.h5"))


@st.cache_resource
def load_alert():
    return AlertAgent(MODELS / "rf_triage.joblib")


routine, alert = load_routine(), load_alert()

# --- Paramètres de la démonstration -------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("1. Entrée vision (CNN)")
    input_mode = st.radio("Source de la probabilité de chute", [MODE_IMAGE, MODE_MANUEL])
    uploaded, manual_prob = None, 0.0
    if input_mode == MODE_IMAGE:
        uploaded = st.file_uploader("Image de la caméra", type=["png", "jpg", "jpeg"])
    else:
        manual_prob = st.slider("Probabilité de chute fournie par le CNN", 0.0, 1.0, 0.9, 0.01)
        st.caption("Mode manuel : le CNN n'est pas exécuté, la valeur est saisie pour tester la décision.")
with right:
    st.subheader("2. Contexte")
    immobile_sec = st.slider("Durée d'immobilité (secondes)", 0, 120, 20)
    scenario = st.selectbox("Scénario de routine journalière", list(SCENARIOS))

if routine.model is None:
    st.warning("GRU non chargé (TensorFlow absent ?) : la routine utilise l'heuristique de repli, "
               "pas le RNN. La méthode est indiquée dans le résultat.")
if not Path(alert.model_path).is_file():
    st.warning("Random Forest introuvable : la décision utilise la règle de repli à seuils fixes.")

# --- Exécution ------------------------------------------------------------------------
if st.button("Exécuter les 3 agents"):
    shown_silhouette, shown_image = None, None
    if input_mode == MODE_IMAGE:
        if uploaded is None:
            st.warning("Chargez une image, ou passez en « Valeur manuelle ».")
            st.stop()
        try:
            vision = load_vision()
        except Exception as exc:
            st.error(f"Impossible de charger le CNN : {exc}. Utilisez le mode « Valeur manuelle ».")
            st.stop()
        image = Image.open(uploaded).convert("RGB")
        if vision.mode == "silhouette":
            vision_out = vision.analyze(image, return_silhouette=True)
            shown_silhouette = vision_out.pop("silhouette")
        else:
            vision_out = vision.analyze(image)
            shown_image = image
    else:
        vision_out = {"agent": "VisionAgent (manuel)", "mode": "manuel", "fall_prob": float(manual_prob),
                      "posture": "Fallen" if manual_prob > 0.5 else "Normal"}

    routine_out = routine.analyze(scenario)
    alert_out = alert.decide(vision_out, routine_out, {"immobile_sec": immobile_sec})

    if shown_silhouette is not None:
        st.image(shown_silhouette, caption="Silhouette analysée (l'image RGB n'est ni affichée ni conservée)", width=240)
    elif shown_image is not None:
        st.image(shown_image, caption="Image analysée (mode RGB : non confidentiel — voir le rapport)", width=300)
        st.info("Modèle RGB : l'image est transmise au CNN. Pour un traitement par silhouette, "
                "entraînez `training/train_cnn_silhouette.ipynb` et copiez ses fichiers dans `models/`.")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"CNN vision ({vision_out['mode']})", POSTURE_FR[vision_out["posture"]], f"{vision_out['fall_prob']:.0%}")
    c2.metric(f"Routine ({routine_out.get('method', 'inconnue')})",
              ROUTINE_FR.get(routine_out["routine_state"], routine_out["routine_state"]),
              f"{routine_out['anomaly_score']:.0%}")
    c3.metric(f"Décision ({alert_out['method']})", alert_out["alert_level"], alert_out["reason"])

    message = LEVEL_FR[alert_out["alert_level"]] + "  (simulation : aucune alerte envoyée)"
    {"NORMAL": st.success, "WARNING": st.warning, "EMERGENCY": st.error}[alert_out["alert_level"]](message)
    if alert_out.get("provenance"):
        st.caption(f"Random Forest entraîné sur : {alert_out['provenance']}.")
