"""Explicit promotion and rollback of a registered model.

python -m prizma_ml.registry register --model dikw  # last trained bundle -> @challenger
python -m prizma_ml.registry promote --model dikw
python -m prizma_ml.registry rollback --model dikw

Promotion scores the challenger, the baselines and the current champion on the frozen test set.
inference-service notices the new @champion within its poll interval (30 s).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference_service.onnx_models import Embedder
from inference_service.registry import TabularModel
from prizma_ml import grade, kt, review
from prizma_ml.evaluate import bootstrap_ci, macro_f1, rule_baseline
from prizma_ml.paths import (
    BUNDLE,
    DATASET,
    GRADE_BUNDLE,
    GRADE_DATASET,
    GRADE_METRICS,
    KT_BUNDLE,
    KT_DATASET,
    KT_METRICS,
    METRICS,
    MODELS,
    REVIEW_BUNDLE,
    REVIEW_DATASET,
    REVIEW_METRICS,
    ROOT,
    params,
    read_rows,
)
from prizma_ml.schemas import DATASET_SCHEMA

FILES = {  # what training leaves behind: metrics, dataset, bundle
    "dikw": (METRICS, DATASET, BUNDLE),
    "kt": (KT_METRICS, KT_DATASET, KT_BUNDLE),
    "grade": (GRADE_METRICS, GRADE_DATASET, GRADE_BUNDLE),
    "review": (REVIEW_METRICS, REVIEW_DATASET, REVIEW_BUNDLE),
}
MODEL_NAMES = tuple(FILES)
TEST_METRIC = {
    "dikw": "test_macro_f1",
    "kt": "test_auc",
    "grade": "test_qwk",
    "review": "test_mae",
}
REFERENCE_ROWS = 5000


def make_client():
    from mlflow import MlflowClient, set_tracking_uri

    set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    return MlflowClient()


def alias(client, name: str, which: str):
    """The aliased version, or None. MLflow raises when the alias does not exist."""
    return next(
        (
            client.get_model_version(name, v)
            for a, v in client.get_registered_model(name).aliases.items()
            if a == which
        ),
        None,
    )


def load(client, name: str, version) -> TabularModel:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = client.download_artifacts(version.run_id, "bundle", tmp)
        return TabularModel.load(name, str(version.version), Path(path))


def labels(model: TabularModel, x: np.ndarray) -> np.ndarray:
    return np.array(model.classes)[model.predict(x).argmax(axis=1)]


def p95_ms(model: TabularModel, x: np.ndarray, rounds: int = 200) -> float:
    times = []
    for i in range(rounds):
        start = time.perf_counter()
        model.predict(x[i % len(x)][None])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 95))


def check_gates(
    challenger: float,
    baseline: float,
    champion: float | None,
    p95: float,
    gates: dict,
    metric: str = "Macro-F1",
    lower_is_better: bool = False,
) -> list[str]:
    """Reasons to refuse; empty means pass."""
    problems = []
    sign = -1 if lower_is_better else 1
    if sign * (challenger - baseline) < gates["min_gain_over_baseline"]:
        problems.append(
            f"{metric} {challenger:.3f} does not beat the best baseline {baseline:.3f}"
            f" by {gates['min_gain_over_baseline']:.2f}"
        )
    if champion is not None and sign * (challenger - champion) <= 0:
        problems.append(f"{metric} {challenger:.3f} does not beat @champion {champion:.3f}")
    if p95 > gates["max_p95_ms"]:
        problems.append(f"p95 {p95:.1f} ms is over {gates['max_p95_ms']} ms")
    return problems


class DikwTest:
    """The frozen DIKW test set: Macro-F1 against the majority class and the keyword rules."""

    metric, label, lower_is_better = "test_macro_f1", "Macro-F1", False

    def __init__(self, embedder=None) -> None:
        df = DATASET_SCHEMA.validate(read_rows(DATASET))
        test = df[df["split"] == "test"]
        self.y = test["label"].to_numpy(dtype=str)
        self.x = (embedder or Embedder(MODELS / "embedder")).embed(test["text"].tolist())
        majority = df.loc[df["split"] == "train", "label"].mode()[0]
        self.baselines = {
            "majority": macro_f1(self.y, np.full(len(self.y), majority)),
            "rules": macro_f1(self.y, rule_baseline(test["text"])),
        }

    def score(self, model: TabularModel) -> float:
        return macro_f1(self.y, labels(model, self.x))

    def details(self, model: TabularModel) -> dict:
        return {"test_macro_f1_ci95": bootstrap_ci(self.y, labels(model, self.x), params()["seed"])}


class KtTest:
    """Held-out students: AUC against the per-concept historical accuracy."""

    metric, label, lower_is_better = "test_auc", "AUC", False

    def __init__(self, _embedder=None) -> None:
        self.x, self.y = kt.load_split("test")
        kt.FEATURES_SCHEMA.validate(pd.DataFrame(self.x.astype(float), columns=list(kt.FEATURES)))
        self.baselines = {"concept_accuracy": kt.scores(self.y, kt.baseline(self.x))["auc"]}

    def score(self, model: TabularModel) -> float:
        return kt.scores(self.y, model.predict(self.x)[:, 1])["auc"]

    def details(self, model: TabularModel) -> dict:
        losses = [
            kt.scores(self.y, p)["log_loss"]
            for p in (model.predict(self.x)[:, 1], kt.baseline(self.x))
        ]
        return dict(
            zip(("test_log_loss", "baseline_log_loss"), (round(v, 4) for v in losses), strict=True)
        )


class GradeTest:
    """Three held-out questions: quadratic weighted kappa against TF-IDF cosine."""

    metric, label, lower_is_better = "test_qwk", "QWK", False

    def __init__(self, _embedder=None) -> None:
        self.data = grade.load_split("test")
        self.x, self.y = self.data["x"], self.data["y"]
        self.baselines = {"tfidf_cosine": self._kappa(grade.baseline_grades(self.data))}

    def _kappa(self, predicted: np.ndarray) -> float:
        return grade.mean_kappa(self.y, predicted, self.data["question"])

    def score(self, model: TabularModel) -> float:
        return self._kappa(model.predict(self.x).argmax(axis=1))

    def details(self, model: TabularModel) -> dict:
        predicted, question = model.predict(self.x).argmax(axis=1), self.data["question"]
        by_question = {
            int(q): round(grade.kappa(self.y[question == q], predicted[question == q]), 3)
            for q in np.unique(question)
        }
        return {
            "by_question": by_question,
            "human_raters": round(self._kappa(self.data["second"]), 4),
        }


class ReviewTest:
    """The last weeks of practice: mean error on recall against the fixed Leitner intervals."""

    metric, label, lower_is_better = "test_mae", "MAE", True

    def __init__(self, _embedder=None) -> None:
        self.data = review.load_split("test")
        self.x, self.y = self.data["x"], self.data["y"]
        found = review.baselines(self.data, float(review.load_split("train")["y"].mean()))
        self.average = found.pop("average")  # reported, not a schedule anyone could follow
        self.baselines = found

    def score(self, model: TabularModel) -> float:
        half_life = model.predict(self.x)[:, 0].astype(float)
        return review.mae(self.y, review.recall(half_life, self.data["days"]))

    def details(self, _model: TabularModel) -> dict:
        return {"average_recall_mae": round(self.average, 4)}


TESTS = {"dikw": DikwTest, "kt": KtTest, "grade": GradeTest, "review": ReviewTest}


def promote(client, name: str, embedder=None) -> int:
    new, old = alias(client, name, "challenger"), alias(client, name, "champion")
    if new is None:
        print("no @challenger registered")
        return 1
    if old is not None and old.version == new.version:
        print(f"v{new.version} is already @champion")
        return 1
    test = TESTS[name](embedder)
    model = load(client, name, new)
    score = test.score(model)
    champion = test.score(load(client, name, old)) if old is not None else None
    report = {
        "version": new.version,
        "test_rows": len(test.y),
        test.metric: round(score, 4),
        **test.details(model),
        "baselines": {k: round(v, 4) for k, v in test.baselines.items()},
        "champion": None if champion is None else round(champion, 4),
        "p95_ms": round(p95_ms(model, test.x), 2),
    }
    gates = params()["gates"]
    best = (min if test.lower_is_better else max)(test.baselines.values())
    problems = check_gates(
        score, best, champion, report["p95_ms"], gates, test.label, test.lower_is_better
    )
    report["passed"] = not problems
    print(json.dumps(report, indent=1))
    client.log_dict(new.run_id, report, "promotion.json")
    client.log_metric(new.run_id, test.metric, score)
    if problems:
        print("NOT PROMOTED\n- " + "\n- ".join(problems))
        return 1
    if old is not None:
        client.set_registered_model_alias(name, "previous", old.version)
    client.set_registered_model_alias(name, "champion", new.version)
    print(f"{name} v{new.version} is now @champion")
    return 0


def rollback(client, name: str) -> int:
    champion, previous = alias(client, name, "champion"), alias(client, name, "previous")
    if champion is None or previous is None:
        print("nothing to roll back to: no @previous")
        return 1
    client.set_registered_model_alias(name, "champion", previous.version)
    # Swapped, so a second rollback undoes the first.
    client.set_registered_model_alias(name, "previous", champion.version)
    print(f"{name}: @champion is back to v{previous.version} (was v{champion.version})")
    return 0


def _reference_rows(n: int) -> np.ndarray:
    return np.random.default_rng(params()["seed"]).permutation(n)[:REFERENCE_ROWS]


def log_reference(name: str, bundle: Path, embedder=None) -> None:
    """The training snapshot monitoring compares with, kept with the model it belongs to."""
    import mlflow

    model = TabularModel.load(name, "0", bundle)
    if name != "dikw":
        x = {
            "kt": lambda: kt.load_split("train")[0],
            "grade": lambda: grade.load_split("train")["x"],
            "review": lambda: review.load_split("train")["x"],
        }[name]()
        x = x[_reference_rows(len(x))].astype(np.float32)
    else:
        df = read_rows(DATASET)
        texts = df.loc[df["split"] == "train", "text"].to_numpy()
        texts = texts[_reference_rows(len(texts))].tolist()
        x = (embedder or Embedder(MODELS / "embedder")).embed(texts)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "reference.npz"
        np.savez_compressed(path, x=x, p=model.predict(x), classes=np.array(model.classes))
        mlflow.log_artifact(str(path))


def _git(*args: str) -> str | None:
    """None outside a checkout (the Airflow image gets GIT_SHA instead)."""
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)  # noqa: S603, S607
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def register(client, name: str, embedder=None) -> str:
    """Log the last trained bundle as a run and point @challenger at it."""
    import mlflow

    metrics_file, dataset, bundle = FILES[name]
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    onnx_sha = hashlib.sha256((bundle / "model.onnx").read_bytes()).hexdigest()
    if onnx_sha != metrics["onnx_sha256"]:
        raise SystemExit("the bundle is not the one the metrics describe: run `make train` first")
    mlflow.set_experiment(name)
    with mlflow.start_run() as run:
        mlflow.log_params({"seed": params()["seed"], "model": metrics.get("model", "logreg")})
        mlflow.log_params({f"rows_{k}": v for k, v in metrics["rows"].items()})
        if "best_c" in metrics:
            mlflow.log_param("c", metrics["best_c"])
        mlflow.log_metrics(
            {
                k: v
                for k, v in metrics.items()
                if k.endswith(("_macro_f1", "_auc", "_log_loss", "_qwk", "_mae"))
            }
        )
        dirty = _git("status", "--porcelain", ".")
        mlflow.set_tags(
            {
                "git_sha": _git("rev-parse", "HEAD") or os.environ.get("GIT_SHA", "unknown"),
                "git_dirty": "unknown" if dirty is None else str(bool(dirty)).lower(),
                "data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "onnx_sha256": onnx_sha,
            }
        )
        if "confusion" in metrics:
            mlflow.log_dict(metrics["confusion"], "confusion_val.json")
        mlflow.log_artifacts(str(bundle), "bundle")
        log_reference(name, bundle, embedder)
    if not client.search_registered_models(f"name='{name}'"):
        client.create_registered_model(name)
    version = client.create_model_version(
        name, f"{run.info.artifact_uri}/bundle", run.info.run_id
    ).version
    client.set_registered_model_alias(name, "challenger", version)
    print(f"registered {name} v{version} as @challenger")
    return str(version)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.registry")
    parser.add_argument("command", choices=["register", "promote", "rollback"])
    parser.add_argument("--model", default="dikw", choices=MODEL_NAMES)
    args = parser.parse_args()
    # MLflow prints emoji, which a Windows console code page cannot encode.
    sys.stdout.reconfigure(errors="replace")
    client = make_client()
    if args.command == "register":
        register(client, args.model)
        return 0
    return {"promote": promote, "rollback": rollback}[args.command](client, args.model)


if __name__ == "__main__":
    raise SystemExit(main())
