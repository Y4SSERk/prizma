"""When to review (F15): memory fades by half every ``half_life`` days.

Shared by training (ml), serving (inference-service) and scheduling (core-service). The model
turns a learner's record on one concept into a half-life; the review falls due when the chance of
still knowing the concept has dropped to ``TARGET_RECALL``.
"""

import math

FEATURES: tuple[str, ...] = ("right", "wrong")
TARGET_RECALL = 0.85  # the same mark that opens the next level
MIN_DAYS, MAX_DAYS = 1.0, 60.0
MIN_HALF_LIFE, MAX_HALF_LIFE = 15 / (24 * 60), 274.0  # 15 minutes to 9 months, as in the paper


def features(right: int, wrong: int) -> list[float]:
    """Square roots: the tenth right answer adds less than the second."""
    return [math.sqrt(1 + right), math.sqrt(1 + wrong)]


def recall(half_life: float, days: float) -> float:
    return 2 ** (-days / half_life)


def interval_days(half_life: float) -> float:
    """Days until the chance of recall falls to the target, within reason."""
    return min(max(-half_life * math.log2(TARGET_RECALL), MIN_DAYS), MAX_DAYS)
