"""Explicit promotion and rollback of a registered model.

python -m prizma_ml.registry register            # last trained bundle -> @challenger
python -m prizma_ml.registry promote --model dikw
python -m prizma_ml.registry rollback --model dikw

Promotion scores the challenger, the baselines and the current champion on the frozen test set.
inference-service notices the new @champion within its poll interval (30 s).
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from inference_service.onnx_models import Embedder
from inference_service.registry import TabularModel
from prizma_ml.evaluate import bootstrap_ci, macro_f1, rule_baseline
from prizma_ml.paths import DATASET, METRICS, MODELS, params, read_rows
from prizma_ml.schemas import DATASET_SCHEMA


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
    challenger: float, baseline: float, champion: float | None, p95: float, gates: dict
) -> list[str]:
    """Reasons to refuse; empty means pass."""
    problems = []
    if challenger - baseline < gates["min_gain_over_baseline"]:
        problems.append(
            f"Macro-F1 {challenger:.3f} does not beat the best baseline {baseline:.3f}"
            f" by {gates['min_gain_over_baseline']:.2f}"
        )
    if champion is not None and challenger <= champion:
        problems.append(f"Macro-F1 {challenger:.3f} does not beat @champion {champion:.3f}")
    if p95 > gates["max_p95_ms"]:
        problems.append(f"p95 {p95:.1f} ms is over {gates['max_p95_ms']} ms")
    return problems


def promote(client, name: str, embedder=None) -> int:
    cfg = params()
    df = DATASET_SCHEMA.validate(read_rows(DATASET))
    test = df[df["split"] == "test"]
    y = test["label"].to_numpy(dtype=str)
    x = (embedder or Embedder(MODELS / "embedder")).embed(test["text"].tolist())

    new, old = alias(client, name, "challenger"), alias(client, name, "champion")
    if new is None:
        print("no @challenger registered")
        return 1
    if old is not None and old.version == new.version:
        print(f"v{new.version} is already @champion")
        return 1
    model = load(client, name, new)
    predicted = labels(model, x)
    score = macro_f1(y, predicted)
    majority = df.loc[df["split"] == "train", "label"].mode()[0]
    baselines = {
        "majority": macro_f1(y, np.full(len(y), majority)),
        "rules": macro_f1(y, rule_baseline(test["text"])),
    }
    champion = macro_f1(y, labels(load(client, name, old), x)) if old is not None else None
    report = {
        "version": new.version,
        "test_rows": len(y),
        "test_macro_f1": round(score, 4),
        "test_macro_f1_ci95": bootstrap_ci(y, predicted, cfg["seed"]),
        "baselines": {k: round(v, 4) for k, v in baselines.items()},
        "champion_macro_f1": None if champion is None else round(champion, 4),
        "p95_ms": round(p95_ms(model, x), 2),
    }
    problems = check_gates(score, max(baselines.values()), champion, report["p95_ms"], cfg["gates"])
    report["passed"] = not problems
    print(json.dumps(report, indent=1))
    client.log_dict(new.run_id, report, "promotion.json")
    client.log_metric(new.run_id, "test_macro_f1", score)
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


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.registry")
    parser.add_argument("command", choices=["register", "promote", "rollback"])
    parser.add_argument("--model", default="dikw", choices=["dikw"])
    args = parser.parse_args()
    if args.command == "register":
        from prizma_ml.train import register

        register(json.loads(METRICS.read_text(encoding="utf-8")))
        return 0
    client = make_client()
    return {"promote": promote, "rollback": rollback}[args.command](client, args.model)


if __name__ == "__main__":
    raise SystemExit(main())
