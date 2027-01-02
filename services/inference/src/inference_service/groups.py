"""Class groups by learning profile (F17): a small Gaussian mixture, k from 1 to 3 by BIC.

Nothing is trained or stored: each call fits the profiles it is given, which takes milliseconds
for a class. Spherical components need about ten numbers each, which a class of thirty can
support. Written on numpy, already in the image, rather than adding scikit-learn and scipy to it;
the tests compare it with scikit-learn.
"""

from dataclasses import dataclass

import numpy as np

MAX_GROUPS = 3
MIN_SIZE = 3  # a smaller group is an individual, not a way a class learns
# BIC alone also splits one long cloud of students. In simulated classes of 30 without groups, 0.35
# keeps more than nine in ten whole, and finds groups 0.3 apart; a needless split costs tokens.
MIN_SILHOUETTE = 0.35
VARIANCE_FLOOR = 1e-3
STARTS = 8
STEPS = 200
TOLERANCE = 1e-5


@dataclass(frozen=True, slots=True)
class Grouping:
    labels: np.ndarray
    bic: list[float]  # for k = 1, 2, 3, as far as the class size allows
    silhouette: float | None  # None with one group

    @property
    def k(self) -> int:
        return int(self.labels.max()) + 1


def centred(profiles: np.ndarray) -> np.ndarray:
    """What someone prefers, not how generously they rate: each profile minus its own mean."""
    return profiles - profiles.mean(axis=1, keepdims=True)


def _log_joint(x: np.ndarray, means: np.ndarray, var: np.ndarray, w: np.ndarray) -> np.ndarray:
    distance = ((x[:, None, :] - means[None]) ** 2).sum(axis=2)
    return np.log(w) - 0.5 * (x.shape[1] * np.log(2 * np.pi * var) + distance / var)


def _seeds(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: each next mean is drawn far from those already chosen."""
    means = [x[rng.integers(len(x))]]
    while len(means) < k:
        gap = np.min([((x - m) ** 2).sum(axis=1) for m in means], axis=0) + 1e-12
        means.append(x[rng.choice(len(x), p=gap / gap.sum())])
    return np.array(means)


def fit(x: np.ndarray, k: int, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Expectation-maximisation from several starts: the best log-likelihood and its labels."""
    n, d = x.shape
    best = (-np.inf, np.zeros(n, dtype=int))
    for _ in range(STARTS if k > 1 else 1):
        means, weights = _seeds(x, k, rng), np.full(k, 1 / k)
        variances = np.full(k, max(float(x.var(axis=0).mean()), VARIANCE_FLOOR))
        previous = -np.inf
        for _ in range(STEPS):
            joint = _log_joint(x, means, variances, weights)
            total = np.logaddexp.reduce(joint, axis=1)
            share = np.exp(joint - total[:, None])
            mass = share.sum(axis=0) + 1e-9
            weights, means = mass / mass.sum(), share.T @ x / mass[:, None]
            distance = ((x[:, None, :] - means[None]) ** 2).sum(axis=2)
            variances = np.maximum((share * distance).sum(axis=0) / (d * mass), VARIANCE_FLOOR)
            if total.sum() - previous < TOLERANCE * n:
                break
            previous = total.sum()
        joint = _log_joint(x, means, variances, weights)
        likelihood = float(np.logaddexp.reduce(joint, axis=1).sum())
        if likelihood > best[0]:
            best = likelihood, joint.argmax(axis=1)
    return best


def bic(likelihood: float, k: int, n: int, d: int) -> float:
    return (k * d + k + k - 1) * float(np.log(n)) - 2 * likelihood


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean of (distance to the nearest other group - own group) / the larger. Groups hold >= 2."""
    distance = np.sqrt(((x[:, None, :] - x[None]) ** 2).sum(axis=2))
    member = labels[:, None] == np.arange(labels.max() + 1)[None]
    sizes, rows = member.sum(axis=0), np.arange(len(x))
    sums = distance @ member
    own = sums[rows, labels] / (sizes[labels] - 1)
    other = sums / sizes
    other[rows, labels] = np.inf
    nearest = other.min(axis=1)
    return float(((nearest - own) / np.maximum(np.maximum(nearest, own), 1e-12)).mean())


def group_profiles(profiles: np.ndarray) -> Grouping:
    """The split with the lowest BIC whose groups are large and distinct enough, else one group.
    Group 0 is the largest."""
    x = centred(np.asarray(profiles, dtype=np.float64))
    n, d = x.shape
    rng = np.random.default_rng(0)  # the same class always gives the same groups
    scores: list[float] = []
    chosen: tuple[float, np.ndarray, float | None] | None = None
    for k in range(1, min(MAX_GROUPS, max(1, n // MIN_SIZE)) + 1):
        likelihood, labels = fit(x, k, rng)
        scores.append(round(bic(likelihood, k, n, d), 2))
        quality = None
        if k > 1:
            if np.bincount(labels, minlength=k).min() < MIN_SIZE:
                continue
            quality = silhouette(x, labels)
            if quality < MIN_SILHOUETTE:
                continue
        if chosen is None or scores[-1] < chosen[0]:
            chosen = scores[-1], labels, quality
    _, labels, quality = chosen  # k = 1 always qualifies
    order = np.argsort(-np.bincount(labels), kind="stable")
    return Grouping(np.argsort(order)[labels], scores, quality)
