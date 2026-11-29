# Démonstration (≈ 5 minutes)

## Préparation (une fois)
```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Si TensorFlow est absent ou le GRU illisible, l'application l'indique et utilise une heuristique de repli (méthode affichée à l'écran).

## Scénarios sans image — choisir « Valeur manuelle (sans image) »

Résultats calculés avec le Random Forest livré, en supposant un score d'anomalie de 0,10 pour une routine normale et de 0,90 pour une
routine anormale (le score réel du GRU varie d'un tirage à l'autre ; avec 0,60 au lieu de 0,90 les décisions E, F et G du RF sont identiques).
La colonne « Règle » montre ce que donnerait la règle à seuils fixes de `training/rules.py`. **À vérifier une fois en direct avant la présentation.**

| # | Situation à raconter | Prob. chute | Scénario de routine | Immobilité | RF | Règle |
|---|---|---|---|---|---|---|
| A | Journée ordinaire | 0,03 | Activité normale | 0 s | NORMAL | NORMAL |
| B | S'asseoir brusquement (faux positif du CNN) | 0,55 | Activité normale | 4 s | NORMAL | VIGILANCE (fausse alarme) |
| C | Sieste sur le canapé | 0,40 | Activité normale | 60 s | NORMAL | NORMAL |
| D | Chute, la personne se relève | 0,85 | Activité normale | 6 s | VIGILANCE | VIGILANCE |
| E | Chute et inactivité | 0,95 | Chute + Inactivité | 60 s | URGENCE | URGENCE |
| F | Éveil nocturne | 0,05 | Éveil nocturne | 10 s | VIGILANCE | VIGILANCE |
| G | Malaise hors champ de la caméra (le CNN ne voit rien) | 0,25 | Chute + Inactivité | 90 s | URGENCE | VIGILANCE (urgence manquée) |

**Message à faire passer** : B et G montrent ce que la fusion apporte par rapport à un seuil unique (moins de fausses alarmes,
moins d'urgences manquées) — avec la réserve que le RF est entraîné sur des données simulées (cf. `docs/PROTOCOLE_ANNOTATION.md`).

## Scénario avec image — choisir « Image (CNN) »
Charger une image de la caméra 0 d'UR Fall (téléchargeable sur Kaggle) : une image d'une séquence `fall-*` pendant la chute, puis une image d'une séquence `adl-*`.
- Sans fichiers de silhouette dans `models/` : mode **RGB** (l'image est affichée, avec un avertissement de confidentialité).
- Avec `vision_cnn_silhouette.keras` et `background.npy` dans `models/` : mode **silhouette** — l'application n'affiche que la silhouette,
  l'image RGB n'est jamais montrée ni conservée. (La silhouette suppose la caméra fixe qui a servi à estimer le fond.)

## Ce que l'application ne fait pas
Pas de flux vidéo, pas de capteur réel, pas d'envoi de SMS ni d'appel : le niveau d'alerte est seulement affiché.
