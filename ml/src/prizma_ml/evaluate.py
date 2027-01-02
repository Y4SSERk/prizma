import re

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from prizma_ml.schemas import LEVELS

# Cue words per level, from the labelling guide. Highest level wins a tie.
RULES = {
    "wisdom": r"\b(should|ought|judg\w+|trade-?offs?|ethic\w*|limitations?|consider whether|"
    r"advantages?|disadvantages?|risks?|decide|decisions?|importan\w+)\b",
    "knowledge": r"\b(how to|steps?|procedure|apply|applying|calculate|use the|example|exercise|"
    r"predict|solve|method|activity|if you)\b",
    "information": r"\b(because|therefore|causes?|caused|results? in|whereas|compared|relat\w+|"
    r"process|leads? to|consists? of|means)\b",
}


def rule_baseline(texts) -> np.ndarray:
    out = []
    for text in texts:
        words = max(len(text.split()), 1)
        scores = {k: len(re.findall(p, text, re.IGNORECASE)) / words for k, p in RULES.items()}
        level = max(scores, key=scores.get)
        out.append(level if scores[level] >= 0.005 else "data")
    return np.array(out)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LEVELS, average="macro", zero_division=0))


def bootstrap_ci(y_true, y_pred, seed: int, rounds: int = 1000) -> tuple[float, float]:
    """95% interval of Macro-F1: the test set is small, one number alone would mislead."""
    k = len(LEVELS)
    codes = np.array(
        [LEVELS.index(a) * k + LEVELS.index(b) for a, b in zip(y_true, y_pred, strict=True)]
    )
    draws = np.random.default_rng(seed).integers(0, len(codes), (rounds, len(codes)))
    # One confusion matrix per resample, then Macro-F1 = mean of 2TP / (row + column totals).
    m = np.stack([np.bincount(codes[d], minlength=k * k) for d in draws]).reshape(rounds, k, k)
    totals = m.sum(axis=1) + m.sum(axis=2)
    scores = (2 * np.diagonal(m, axis1=1, axis2=2) / np.maximum(totals, 1)).mean(axis=1)
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def confusion(y_true, y_pred) -> dict[str, dict[str, int]]:
    m = confusion_matrix(y_true, y_pred, labels=LEVELS)
    return {t: {p: int(m[i, j]) for j, p in enumerate(LEVELS)} for i, t in enumerate(LEVELS)}
