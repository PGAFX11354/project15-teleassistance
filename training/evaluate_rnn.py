"""Évalue le GRU livré (sans le ré-entraîner) sur des journées simulées « fraîches ».

    python -m training.evaluate_rnn                  # 200 journées par type, graine 123
    python -m training.evaluate_rnn --days 500 --seed 7

Pour chaque type de journée (normale, après-midi inactif, éveil nocturne) on génère
des journées jamais vues, on les « observe » à travers les vraies erreurs du
classifieur HAR (pools du fichier JSON), puis on calcule le score d'anomalie du GRU.
Sorties : results/rnn_evaluation.json + tableau à copier dans le rapport.

ATTENTION : les journées sont simulées (aucun jeu public ne fournit de journées
complètes) ; ces chiffres valident le pipeline, pas une détection chez une personne réelle.
Nécessite TensorFlow (le modèle .h5 est chargé).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from agents.routine_agent import RoutineAgent
from agents.routine_sim import awake_at_night, inactive_afternoon, normal_day, observe

ROOT = Path(__file__).resolve().parents[1]
TYPES = [("journée normale", normal_day), ("après-midi inactif", inactive_afternoon),
         ("éveil nocturne", awake_at_night)]


def evaluate(agent: RoutineAgent, n_days: int = 200, seed: int = 123, threshold: float = 0.5) -> dict:
    if agent.model is None:
        raise RuntimeError("Le GRU n'a pas pu être chargé (TensorFlow requis) : évaluation impossible.")
    rng = np.random.default_rng(seed)
    scores = {}
    for name, make in TYPES:
        days = [make(rng) for _ in range(n_days)]
        if agent.pools:
            days = [observe(d, agent.pools, rng) for d in days]
        scores[name] = np.array([agent.analyze(d.tolist())["anomaly_score"] for d in days])
    normal = scores["journée normale"]
    result = {"n_days_per_type": n_days, "seed": seed, "threshold": threshold, "types": {}}
    for name, s in scores.items():
        row = {"mean_score": float(s.mean()), "flagged_rate": float((s >= threshold).mean())}
        if name != "journée normale":
            row["auc_vs_normal"] = float(roc_auc_score(
                np.r_[np.zeros(len(normal)), np.ones(len(s))], np.r_[normal, s]))
        result["types"][name] = row
    return result


def as_markdown(result: dict) -> str:
    lines = ["| Type de journée | Score moyen | Part signalée (score ≥ 0,5) | AUC vs normale |", "|---|---|---|---|"]
    for name, r in result["types"].items():
        auc = f"{r['auc_vs_normal']:.3f}" if "auc_vs_normal" in r else "—"
        lines.append(f"| {name} | {r['mean_score']:.2f} | {r['flagged_rate']:.0%} | {auc} |")
    return "\n".join(lines)


def main(days=200, seed=123, out=None):
    agent = RoutineAgent(str(ROOT / "models" / "rnn_routine.h5"))
    result = evaluate(agent, days, seed)
    out = Path(out or ROOT / "results" / "rnn_evaluation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(as_markdown(result))
    print(f"\nRésultats enregistrés dans {out}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out")
    a = parser.parse_args()
    main(a.days, a.seed, a.out)
