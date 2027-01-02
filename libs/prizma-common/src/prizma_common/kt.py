"""Knowledge-tracing features, shared by training (ml) and serving (core-service).

One implementation on purpose: the model must see in production exactly what it was trained on.
Features describe a learner's history only, never which concept it is, so a model trained on
ASSISTments works on concepts it has never seen.
"""

import math
from collections import deque
from dataclasses import dataclass, field

FEATURES: tuple[str, ...] = (
    "skill_attempts",  # log1p of earlier answers on this concept
    "skill_rate",  # smoothed share correct on this concept
    "skill_recent5",  # the same over the last 5 answers on it
    "skill_streak",  # +n after n correct in a row, -n after n wrong, within +-10
    "skill_gap",  # log1p of answers on other concepts since the last one on this
    "total_attempts",
    "total_rate",
    "recent5",
    "recent20",
    "skill_prior",  # share correct among other learners on this concept
)
# More correct answers can never lower the predicted mastery (LightGBM monotone constraints).
MONOTONE: tuple[int, ...] = (0, 1, 1, 1, 0, 0, 1, 1, 1, 1)
DEFAULT_PRIOR = 0.65  # a concept nobody has answered yet
PRIOR_WEIGHT = 20.0


def smoothed(correct: float, n: float, prior: float = 0.5, weight: float = 2.0) -> float:
    return (correct + prior * weight) / (n + weight)


def skill_prior(correct: int, n: int) -> float:
    """Concept difficulty from other learners, pulled to the default while data is scarce."""
    return smoothed(correct, n, DEFAULT_PRIOR, PRIOR_WEIGHT)


@dataclass(slots=True)
class _Skill:
    n: int = 0
    correct: int = 0
    streak: int = 0
    last_seen: int = 0
    recent: deque[int] = field(default_factory=lambda: deque(maxlen=5))


class Learner:
    """A learner's running state: ``features(skill)`` before an answer, ``observe`` after it."""

    def __init__(self) -> None:
        self.n = 0
        self.correct = 0
        self.recent: deque[int] = deque(maxlen=20)
        self.skills: dict[object, _Skill] = {}

    def observe(self, skill: object, correct: bool) -> None:
        s = self.skills.setdefault(skill, _Skill())
        value = int(correct)
        self.n += 1
        self.correct += value
        self.recent.append(value)
        s.n += 1
        s.correct += value
        s.recent.append(value)
        s.last_seen = self.n
        if correct:
            s.streak = 1 if s.streak < 0 else min(s.streak + 1, 10)
        else:
            s.streak = -1 if s.streak > 0 else max(s.streak - 1, -10)

    def counts(self, skill: object) -> tuple[int, int]:
        """Right and wrong answers on this concept so far."""
        s = self.skills.get(skill) or _Skill()
        return s.correct, s.n - s.correct

    def features(self, skill: object, prior: float = DEFAULT_PRIOR) -> list[float]:
        s = self.skills.get(skill) or _Skill()
        last5 = list(self.recent)[-5:]
        return [
            math.log1p(s.n),
            smoothed(s.correct, s.n),
            smoothed(sum(s.recent), len(s.recent)),
            float(s.streak),
            math.log1p(self.n - s.last_seen) if s.n else 0.0,
            math.log1p(self.n),
            smoothed(self.correct, self.n),
            smoothed(sum(last5), len(last5)),
            smoothed(sum(self.recent), len(self.recent)),
            float(prior),
        ]
