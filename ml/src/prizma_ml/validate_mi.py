"""Does the MI test measure what it claims? (F21): exploratory, then confirmatory factor analysis.

make validate-mi    # exports the anonymous answers from core-service, then runs this

1. Cronbach's alpha per intelligence (``alpha.py``), target 0.7 or more.
2. Exploratory: how many factors the answers hold (Horn's parallel analysis), and whether each
   statement belongs most to its own intelligence.
3. Confirmatory: nine related intelligences with four statements each, fitted by maximum
   likelihood; target CFI 0.90 or more.

With 400 respondents or more the two analyses use different halves, so the second is a real test
of the first. The pilot needs 200; below that nothing is concluded. Answers from 1 to 5 are
treated as numbers, the usual approximation for five points.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.stats import chi2
from sklearn.decomposition import FactorAnalysis

from prizma_ml.alpha import by_intelligence
from prizma_ml.paths import params

MIN_RESPONDENTS = 200
SPLIT_FROM = 400
MIN_CFI = 0.90
MAX_CORRELATION = 0.98  # two intelligences closer than this are one


def groups_of(columns) -> tuple[list[str], np.ndarray]:
    """The intelligences, and which one each statement belongs to."""
    names = list(dict.fromkeys(c.rsplit("_", 1)[0] for c in columns))
    return names, np.array([names.index(c.rsplit("_", 1)[0]) for c in columns])


def check_variance(x: np.ndarray, columns) -> None:
    flat = [c for c, s in zip(columns, x.std(axis=0), strict=True) if s == 0]
    if flat:
        raise ValueError(f"everyone gave the same answer to {', '.join(flat)}")


def factor_count(x: np.ndarray, rng: np.random.Generator, rounds: int = 50) -> int:
    """Horn's parallel analysis: keep the factors stronger than in random data of the same size."""
    real = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))[::-1]
    noise = [
        np.linalg.eigvalsh(np.corrcoef(rng.normal(size=x.shape), rowvar=False))[::-1]
        for _ in range(rounds)
    ]
    above = real > np.percentile(noise, 95, axis=0)
    return int(len(above) if above.all() else above.argmin())


def exploratory(x: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Share of each group's statements that load most on the group's own factor."""
    k = int(groups.max()) + 1
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    loadings = np.abs(
        FactorAnalysis(k, rotation="varimax", svd_method="lapack", random_state=seed)
        .fit(z)
        .components_
    )
    strength = np.stack([loadings[:, groups == g].mean(axis=1) for g in range(k)])
    _, factor = linear_sum_assignment(-strength)  # factors come in no particular order
    return np.array(
        [(loadings[:, groups == g].argmax(axis=0) == factor[g]).mean() for g in range(k)]
    )


@dataclass(frozen=True, slots=True)
class Fit:
    cfi: float
    rmsea: float
    srmr: float
    chi2: float
    df: int
    p_value: float
    loadings: np.ndarray  # one per statement, on its own intelligence
    correlations: np.ndarray  # between intelligences
    converged: bool


def confirmatory(x: np.ndarray, groups: np.ndarray) -> Fit:
    """Each statement loads on its own factor only; the factors may correlate."""
    n, p = x.shape
    k = int(groups.max()) + 1
    s = np.corrcoef(x, rowvar=False)
    _, log_det = np.linalg.slogdet(s)
    if not np.isfinite(log_det) or np.linalg.eigvalsh(s)[0] < 1e-8:
        raise ValueError("some statements repeat each other, or there are too few respondents")
    upper = np.triu_indices(k, 1)
    rows = np.arange(p)

    def unpack(theta: np.ndarray):
        loadings = np.zeros((p, k))
        loadings[rows, groups] = theta[:p]
        phi = np.eye(k)
        phi[upper] = theta[2 * p :]
        phi.T[upper] = theta[2 * p :]
        return loadings, phi, theta[p : 2 * p]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        loadings, phi, psi = unpack(theta)
        sigma = loadings @ phi @ loadings.T + np.diag(psi)
        sign, det = np.linalg.slogdet(sigma)
        if sign <= 0:
            return 1e6, np.zeros_like(theta)
        inverse = np.linalg.inv(sigma)
        value = det + np.trace(s @ inverse) - log_det - p
        w = inverse @ (sigma - s) @ inverse
        d_phi = loadings.T @ w @ loadings
        slopes = [(2 * w @ loadings @ phi)[rows, groups], np.diag(w), 2 * d_phi[upper]]
        return float(value), np.concatenate(slopes)

    start = np.concatenate([np.full(p, 0.6), np.full(p, 0.6), np.full(len(upper[0]), 0.2)])
    bounds = [(-2, 2)] * p + [(0.01, 2)] * p + [(-MAX_CORRELATION, MAX_CORRELATION)] * len(upper[0])
    found = minimize(
        objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000}
    )
    loadings, phi, psi = unpack(found.x)
    chi, df = (n - 1) * max(found.fun, 0), p * (p + 1) // 2 - len(start)
    chi_null, df_null = -(n - 1) * log_det, p * (p - 1) // 2
    excess = max(chi - df, 0)
    worst = max(chi_null - df_null, excess)
    gap = (s - loadings @ phi @ loadings.T - np.diag(psi))[np.tril_indices(p)]
    return Fit(
        cfi=1 - excess / worst if worst > 0 else 1.0,
        rmsea=float(np.sqrt(excess / (df * (n - 1)))),
        srmr=float(np.sqrt(np.mean(gap**2))),
        chi2=float(chi),
        df=df,
        p_value=float(chi2.sf(chi, df)),
        loadings=loadings[rows, groups],
        correlations=phi,
        converged=bool(found.success),
    )


@dataclass(frozen=True, slots=True)
class Report:
    table: pd.DataFrame
    fit: Fit
    factors: int
    split: bool

    @property
    def passed(self) -> bool:
        return bool(self.table["alpha_ok"].all()) and self.fit.converged and self.fit.cfi >= MIN_CFI


def validate(answers: pd.DataFrame, seed: int) -> Report:
    alphas = by_intelligence(answers)  # also checks the columns and the 1 to 5 range
    names, groups = groups_of(answers.columns)
    if len(answers) < MIN_RESPONDENTS:
        raise ValueError(f"{len(answers)} respondents, the pilot needs {MIN_RESPONDENTS}")
    x = answers.to_numpy(dtype=float)
    check_variance(x, answers.columns)
    rng = np.random.default_rng(seed)
    split = len(x) >= SPLIT_FROM
    order = rng.permutation(len(x))
    first, second = (x[order[::2]], x[order[1::2]]) if split else (x, x)
    for half in (first, second):
        check_variance(half, answers.columns)
    own = exploratory(first, groups, seed)
    fit = confirmatory(second, groups)
    closest = np.abs(fit.correlations - np.eye(len(names)))
    table = pd.DataFrame(
        {
            "intelligence": names,
            "alpha": alphas["alpha"],
            "alpha_ok": alphas["ok"],
            "own_factor": own.round(2),
            "lowest_loading": [fit.loadings[groups == g].min().round(2) for g in range(len(names))],
            "closest_to": [names[i] for i in closest.argmax(axis=1)],
            "correlation": closest.max(axis=1).round(2),
        }
    )
    return Report(table, fit, factor_count(first, rng), split)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.validate_mi")
    parser.add_argument("csv", type=Path, nargs="?", help="default: standard input")
    path = parser.parse_args().csv
    try:
        answers = pd.read_csv(path or sys.stdin)
        report = validate(answers, params()["seed"])
    except ValueError as exc:  # also an empty export
        print(f"cannot validate the test: {exc}", file=sys.stderr)
        return 1
    fit = report.fit
    print(report.table.to_string(index=False))
    halves = "on separate halves" if report.split else "both on all answers (400 needed to split)"
    print(f"\n{len(answers)} respondents, exploratory and confirmatory {halves}")
    print(f"factors found: {report.factors}, expected {len(report.table)}")
    print(
        f"CFI {fit.cfi:.3f} (target >= {MIN_CFI}), RMSEA {fit.rmsea:.3f} (good under 0.06), "
        f"SRMR {fit.srmr:.3f} (good under 0.08), chi2 {fit.chi2:.0f} on {fit.df} df"
    )
    if not fit.converged:
        print("The confirmatory model did not converge: do not trust these numbers.")
    print("VALID" if report.passed else "NOT VALID: reword the statements marked above")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
