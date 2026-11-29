"""Génère le jeu de données de fusion (simulé, protocole documenté).

    python -m training.build_fusion_dataset            ->  data/fusion/fusion_cases.csv

Méthode (détails : docs/PROTOCOLE_ANNOTATION.md)
------------------------------------------------
1. On définit des *situations* (ex. « chute avec inactivité », « repos allongé »).
   Le niveau d'alerte attendu (NORMAL / WARNING / EMERGENCY) est fixé par le
   protocole pour chaque situation : il ne dépend PAS des seuils de rules.py.
2. Pour chaque cas, on tire les trois mesures que le RF reçoit en production
   (fall_prob du CNN, anomaly_score du GRU, immobile_sec) selon des lois qui
   se chevauchent volontairement (le CNN se trompe, la routine est ambiguë).
3. Chaque « foyer » (subject_id) a un léger biais de calibration propre.
4. Un faible taux de désaccord d'annotateur est simulé (labels voisins).

Les lois sont des HYPOTHÈSES de simulation, non calibrées sur le CNN réel :
le jeu sert à démontrer et tester la chaîne de décision, pas à la valider cliniquement.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "fusion" / "fusion_cases.csv"
SEED = 2026
N_HOUSEHOLDS = 40
IMMOBILE_CAP = 120.0           # la démo limite l'immobilité à 120 s
FALL_SHIFT_SD, ANOMALY_SHIFT_SD = 0.35, 0.25     # biais de calibration par foyer (échelle logit)
DISAGREEMENT = {"borderline": 0.08, "other": 0.015}

# situation -> niveau attendu, effectif, lois (Beta(a, b) ; immobilité : ("uniform", lo, hi) ou ("expo", moyenne))
SITUATIONS = {
    "activite_normale":        dict(level="NORMAL",    n=900, fall=(1.2, 12), anom=(1.5, 9),  imm=("expo", 2.5), borderline=False),
    "repos_allonge":           dict(level="NORMAL",    n=400, fall=(3, 5),    anom=(2, 8),    imm=("uniform", 15, 120), borderline=False),
    "pose_brusque_ou_ramassage": dict(level="NORMAL",  n=300, fall=(4, 4),    anom=(1.5, 9),  imm=("uniform", 0, 8), borderline=True),
    "anomalie_routine_sans_chute": dict(level="WARNING", n=250, fall=(1.5, 10), anom=(8, 2),  imm=("uniform", 0, 30), borderline=False),
    "chute_recuperee":         dict(level="WARNING",   n=250, fall=(8, 2),    anom=(2.5, 6),  imm=("uniform", 1, 14), borderline=True),
    "chute_avec_inactivite":   dict(level="EMERGENCY", n=300, fall=(9, 1.5),  anom=(4, 4),    imm=("uniform", 6, 120), borderline=False),
    "malaise_hors_champ":      dict(level="EMERGENCY", n=200, fall=(2, 5),    anom=(7, 2.5),  imm=("uniform", 40, 120), borderline=False),
}
NEIGHBOUR = {"NORMAL": ["WARNING"], "WARNING": ["NORMAL", "EMERGENCY"], "EMERGENCY": ["WARNING"]}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _immobile(spec, n, rng):
    if spec[0] == "uniform":
        return rng.uniform(spec[1], spec[2], n)
    if spec[0] == "expo":
        return rng.exponential(spec[1], n)
    raise ValueError(spec)


def build(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fall_bias = rng.normal(0, FALL_SHIFT_SD, N_HOUSEHOLDS)
    anom_bias = rng.normal(0, ANOMALY_SHIFT_SD, N_HOUSEHOLDS)
    parts = []
    for name, s in SITUATIONS.items():
        n = s["n"]
        hh = rng.integers(0, N_HOUSEHOLDS, n)
        fall = _sigmoid(_logit(rng.beta(*s["fall"], n)) + fall_bias[hh])
        anom = _sigmoid(_logit(rng.beta(*s["anom"], n)) + anom_bias[hh])
        imm = np.clip(_immobile(s["imm"], n, rng), 0, IMMOBILE_CAP)
        rate = DISAGREEMENT["borderline" if s["borderline"] else "other"]
        flip = rng.random(n) < rate
        label = np.array([s["level"]] * n, dtype=object)
        for i in np.where(flip)[0]:
            label[i] = rng.choice(NEIGHBOUR[s["level"]])
        parts.append(pd.DataFrame({
            "subject_id": [f"foyer_{h:02d}" for h in hh],
            "situation": name,
            "fall_prob": fall.round(4),
            "anomaly_score": anom.round(4),
            "immobile_sec": imm.round(1),
            "alert_level": label,
            "label_flipped": flip,
        }))
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "case_id", [f"c{i:04d}" for i in range(len(df))])
    return df


def main(out: Path = DEFAULT_OUT, seed: int = SEED) -> pd.DataFrame:
    df = build(seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} cas écrits dans {out}  (graine {seed})")
    print(pd.crosstab(df["situation"], df["alert_level"]).to_string())
    print(f"Désaccords d'annotateur simulés : {df['label_flipped'].mean():.1%}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=SEED)
    a = parser.parse_args()
    main(Path(a.out), a.seed)
