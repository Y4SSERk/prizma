"""What CI checks without training: the committed data, metrics and pipeline agree.

    uv run python -m prizma_ml.ci

Labels pass their Pandera schema, no PDF sits in two splits, the metrics and parameters are those
of the last `dvc repro`, and each model still beats its baselines.
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pandera.errors
import yaml

from prizma_ml.paths import ROOT
from prizma_ml.schemas import LABELS_SCHEMA, SPLIT_NAMES


def check_labels(root: Path) -> list[str]:
    labels = pd.read_csv(root / "labels" / "dikw.csv")
    try:
        LABELS_SCHEMA.validate(labels, lazy=True)
    except pandera.errors.SchemaErrors as exc:
        return [f"labels/dikw.csv: {exc.failure_cases.head().to_dict('records')}"]
    splits = json.loads((root / "labels" / "splits.json").read_text(encoding="utf-8"))
    problems = [
        f"splits.json: {pdf} is in {s!r}" for pdf, s in splits.items() if s not in SPLIT_NAMES
    ]
    if missing := set(SPLIT_NAMES) - set(splits.values()):
        problems.append(f"splits.json: nothing in {sorted(missing)}")
    return problems


def check_lock(root: Path) -> list[str]:
    """Metrics edited by hand, or parameters changed without `dvc repro`."""
    stages = yaml.safe_load((root / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    problems = []
    for name, stage in stages.items():
        for out in stage.get("outs", []):
            path = root / out["path"]
            if path.suffix == ".json" and hashlib.md5(path.read_bytes()).hexdigest() != out["md5"]:  # noqa: S324
                problems.append(f"{out['path']} is not the output of the last `dvc repro` ({name})")
        locked = stage.get("params", {}).get("params.yaml", {})
        problems += [
            f"params.yaml: {key} changed since the last `dvc repro` ({name})"
            for key, value in locked.items()
            if params.get(key) != value
        ]
    return problems


def check_metrics(root: Path) -> list[str]:
    dikw = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    kt = json.loads((root / "metrics_kt.json").read_text(encoding="utf-8"))
    best = max(dikw["baseline_majority_macro_f1"], dikw["baseline_rules_macro_f1"])
    problems = []
    if dikw["val_macro_f1"] <= best:
        problems.append(f"dikw: macro-F1 {dikw['val_macro_f1']} does not beat {best}")
    if kt["val_auc"] <= kt["baseline_val_auc"]:
        problems.append(f"kt: AUC {kt['val_auc']} does not beat {kt['baseline_val_auc']}")
    grade = json.loads((root / "metrics_grade.json").read_text(encoding="utf-8"))
    if grade["cv_qwk"] <= grade["baseline_cv_qwk"]:
        problems.append(f"grade: QWK {grade['cv_qwk']} does not beat {grade['baseline_cv_qwk']}")
    return problems


def problems(root: Path = ROOT) -> list[str]:
    return [*check_labels(root), *check_lock(root), *check_metrics(root)]


def main() -> int:
    found = problems()
    for line in found:
        print(line, file=sys.stderr)
    print(f"{len(found)} problems in the committed data and metrics")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
