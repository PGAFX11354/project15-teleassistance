"""Règle de repli (démonstration) pour la décision d'alerte.

Cette règle sert uniquement de *référence de comparaison* et de secours si le
Random Forest n'est pas disponible. Les seuils ne sont ni médicaux ni des
consignes d'appel au SAMU. Elle n'est JAMAIS utilisée pour fabriquer des labels
d'entraînement (voir docs/PROTOCOLE_ANNOTATION.md).
"""

LEVELS = ("NORMAL", "WARNING", "EMERGENCY")


def rule_based_level(fall_prob: float, anomaly_score: float, immobile_sec: float) -> str:
    """Niveau d'alerte selon des seuils fixes.

    - EMERGENCY : probabilité de chute >= 0,80 ET immobilité >= 10 s
    - WARNING   : probabilité de chute >= 0,50 OU score d'anomalie >= 0,75
    - NORMAL    : sinon
    """
    if fall_prob >= 0.80 and immobile_sec >= 10:
        return "EMERGENCY"
    if fall_prob >= 0.50 or anomaly_score >= 0.75:
        return "WARNING"
    return "NORMAL"
