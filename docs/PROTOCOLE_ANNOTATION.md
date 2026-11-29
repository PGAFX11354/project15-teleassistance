# Protocole d'annotation du jeu de fusion (Random Forest)

**Statut : jeu simulé.** Aucun jeu public ne fournit à la fois la sortie d'un CNN de chute, un score de routine et un
niveau d'alerte décidé par des soignants. Ce protocole décrit comment le jeu `data/fusion/fusion_cases.csv` a été construit
et pourquoi ses labels ne sont pas circulaires.

## Principe

1. On définit sept **situations** réalistes. Pour chacune, le protocole fixe le **niveau d'alerte attendu** :
   `NORMAL` (aucune action), `WARNING` (prévenir un proche), `EMERGENCY` (contacter les secours).
2. Pour chaque cas, on tire les trois mesures que le RF reçoit en production — `fall_prob` (CNN), `anomaly_score` (GRU),
   `immobile_sec` — à partir de lois propres à la situation, **qui se chevauchent** (le CNN se trompe, la routine est ambiguë).
3. Le **label dépend de la situation**, jamais d'un seuil sur les mesures. La règle de repli (`training/rules.py`) n'intervient
   pas dans la génération ; un test automatique vérifie que cette règle ne retrouve pas les labels (accord < 90 %).

## Les sept situations

| Situation | Niveau attendu | Idée | `fall_prob` | `anomaly_score` | `immobile_sec` | n |
|---|---|---|---|---|---|---|
| activité normale | NORMAL | marche, assis, debout | Beta(1,2 ; 12) | Beta(1,5 ; 9) | exp. (moy. 2,5 s) | 900 |
| repos allongé | NORMAL | sieste, canapé : posture couchée *normale* | Beta(3 ; 5) | Beta(2 ; 8) | U(15 ; 120) | 400 |
| pose brusque / ramassage | NORMAL | faux positif classique du CNN | Beta(4 ; 4) | Beta(1,5 ; 9) | U(0 ; 8) | 300 |
| anomalie de routine sans chute | WARNING | éveil nocturne, journée inhabituelle | Beta(1,5 ; 10) | Beta(8 ; 2) | U(0 ; 30) | 250 |
| chute récupérée | WARNING | la personne se relève seule | Beta(8 ; 2) | Beta(2,5 ; 6) | U(1 ; 14) | 250 |
| chute avec inactivité | EMERGENCY | la personne ne se relève pas | Beta(9 ; 1,5) | Beta(4 ; 4) | U(6 ; 120) | 300 |
| malaise hors champ | EMERGENCY | effondrement non vu par la caméra (CNN peu sûr), routine très anormale, longue immobilité | Beta(2 ; 5) | Beta(7 ; 2,5) | U(40 ; 120) | 200 |

Les valeurs d'immobilité sont plafonnées à 120 s (limite du curseur de l'application).

## Éléments de réalisme ajoutés

- **40 foyers simulés** (`subject_id`) ; chacun a un petit biais de calibration du CNN et de la routine (loi normale sur l'échelle logit).
  L'évaluation sépare les foyers : aucun foyer n'est vu à la fois à l'apprentissage et au test.
- **Désaccord d'annotateur** : 8 % des cas des situations frontières (pose brusque, chute récupérée) et 1,5 % des autres reçoivent
  le niveau voisin. Taux effectif : 2,5 % (colonne `label_flipped`).

## Ce que ce jeu permet — et ne permet pas

- Il permet de **tester et démontrer la chaîne de décision**, de comparer le RF à une règle simple et de vérifier qu'il ne dégrade pas
  les situations fréquentes.
- Le RF obtient de meilleurs résultats que la règle **en partie par construction** : certaines situations (`malaise hors champ`,
  `repos allongé`) ne s'expriment pas avec un seul seuil. Ce n'est pas une preuve de performance en conditions réelles.
- Les lois de tirage sont des hypothèses, pas des mesures du CNN réel. Les seuils d'immobilité (6, 10, 40 s…) sont des valeurs de
  démonstration, **pas des recommandations médicales** ni des consignes pour appeler le SAMU.
- Pour un usage réel il faudrait des données annotées par des professionnels, collectées avec consentement.

## Reproduire

```powershell
python -m training.build_fusion_dataset     # régénère data/fusion/fusion_cases.csv (graine 2026)
python -m training.train_rf data/fusion/fusion_cases.csv
```
