"""Cronbach's alpha of the MI test (F21): do the 4 statements of an intelligence agree?

make alpha    # exports the anonymous answers from core-service, then runs this

Target: 0.7 or more. Below about 30 respondents the number is reported but means little.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

TARGET = 0.7
MIN_RESPONDENTS = 30


def cronbach_alpha(items: np.ndarray) -> float:
    """``items``: one row per respondent, one column per statement. NaN without any variance."""
    _, k = items.shape
    total = items.sum(axis=1).var(ddof=1)
    if k < 2 or total == 0:
        return float("nan")
    return float(k / (k - 1) * (1 - items.var(axis=0, ddof=1).sum() / total))


def by_intelligence(answers: pd.DataFrame) -> pd.DataFrame:
    """Columns are named ``<intelligence>_<n>``, as core-service exports them."""
    pa.DataFrameSchema(
        {r"^[a-z_]+_\d+$": pa.Column(int, pa.Check.in_range(1, 5), regex=True)}, strict=True
    ).validate(answers)
    if len(answers) < 2:
        raise ValueError("alpha needs at least two respondents")
    groups: dict[str, list[str]] = {}
    for column in answers.columns:
        groups.setdefault(column.rsplit("_", 1)[0], []).append(column)
    rows = []
    for name, columns in groups.items():
        value = cronbach_alpha(answers[columns].to_numpy(dtype=float))
        rows.append({"intelligence": name, "items": len(columns), "alpha": round(value, 3)})
    return pd.DataFrame(rows).assign(ok=lambda d: d["alpha"] >= TARGET)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.alpha")
    parser.add_argument("csv", type=Path, nargs="?", help="default: standard input")
    path = parser.parse_args().csv
    try:
        answers = pd.read_csv(path or sys.stdin)
        report = by_intelligence(answers)
    except ValueError as exc:  # also an empty export
        print(f"cannot compute alpha: {exc}", file=sys.stderr)
        return 1
    print(report.to_string(index=False))
    print(f"{len(answers)} respondents, target alpha >= {TARGET}")
    if len(answers) < MIN_RESPONDENTS:
        print(f"Fewer than {MIN_RESPONDENTS} respondents: do not draw conclusions yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
