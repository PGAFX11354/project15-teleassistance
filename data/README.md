# Données

Les données Kaggle brutes ne sont **pas** redistribuées (voir les licences sur Kaggle).

| Jeu | Rôle | Où | Dans ce dépôt |
|---|---|---|---|
| UR Fall Detection (images RGB, caméra 0) | entraîner le CNN | Kaggle `shahliza27/ur-fall-detection-dataset` | non — seul `training/ur_fall_manifest.csv` (chemins + découpage) |
| Human Activity Recognition (smartphones) | prédictions d'activité réalistes pour la routine | Kaggle (fichier `train.csv`, 7 352 fenêtres, 21 sujets) | non — seules les prédictions agrégées sont dans `models/rnn_routine.json` |
| Fusion (CNN + GRU + immobilité → alerte) | entraîner le Random Forest | `data/fusion/fusion_cases.csv` | **oui, simulé** (voir ci-dessous) |

## `data/fusion/fusion_cases.csv` — données simulées

2 600 cas générés par `python -m training.build_fusion_dataset` (graine 2026, reproductible à l'identique). Chaque cas est une
*situation* (chute avec inactivité, repos allongé, pose brusque…) dont le niveau d'alerte attendu est fixé par un protocole écrit :
[`docs/PROTOCOLE_ANNOTATION.md`](../docs/PROTOCOLE_ANNOTATION.md). Les mesures (`fall_prob`, `anomaly_score`, `immobile_sec`) sont tirées de lois
choisies par hypothèse. **Ce ne sont pas des données de patients** et le jeu ne permet aucune conclusion clinique.

Colonnes : `case_id, subject_id` (foyer simulé), `situation`, `fall_prob`, `anomaly_score`, `immobile_sec`, `alert_level`, `label_flipped`
(désaccord d'annotateur simulé). Le RF n'utilise que les trois mesures ; `subject_id` sert à séparer les foyers entre apprentissage et test.

## Reproduire les entraînements

```powershell
# RNN : HAR -> prédictions réalistes -> GRU (déposer d'abord data/raw/train.csv)
python -m training.prepare_har          # écrit aussi results/har_rf_cv.json
python -m training.train_rnn
python -m training.evaluate_rnn         # écrit results/rnn_evaluation.json

# Random Forest de décision
python -m training.build_fusion_dataset
python -m training.train_rf data/fusion/fusion_cases.csv
```

CNN : voir `training/train_cnn.ipynb` (RGB, déjà exécuté) et `training/train_cnn_silhouette.ipynb` (silhouettes, à exécuter sur Kaggle ;
adapter `UR_FALL_ROOT` si l'exécution est locale). Le découpage se fait **par séquence** : ne jamais mélanger les images d'une même séquence
entre apprentissage et test.
