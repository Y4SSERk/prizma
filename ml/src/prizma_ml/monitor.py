"""Drift and delayed evaluation (spec section 8). Airflow runs it daily; the log stays in SQLite.

python -m prizma_ml.monitor labels            # join late labels onto the prediction log
python -m prizma_ml.monitor check             # drift + delayed metrics -> Prometheus gauges
python -m prizma_ml.monitor check --simulated # the same on `make simulate-drift` rows
python -m prizma_ml.monitor propose           # flag a retrain on the champion; never promotes

Reference = the champion's own training snapshot, logged with it in MLflow (``reference.npz``).
Current = the last 7 days of inference-service's log, read through its admin API.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import f1_score, roc_auc_score

from prizma_common.kt import FEATURES
from prizma_ml.paths import BUILD, params

MODELS = ("dikw", "kt")
REPORT = BUILD / "monitoring.json"
DAY = 24 * 3600.0
EMBEDDING_SHIFT = "embedding_shift"  # a cosine distance: not on the PSI scale of the others


# --- statistics ----------------------------------------------------------------------------------


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index over the reference's deciles; over 0.2 means drift.

    Chance alone gives about bins / rows, so small samples get wider bins (20 rows each or more).
    """
    bins = min(bins, max(3, len(current) // 20))
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    # The log keeps 5 decimals: without this margin, a logged 2/3 lands above an edge at 2/3.
    edges = edges + 1e-4
    shares = []
    for values in (reference, current):
        # side="left": a value equal to an edge (common with counts) stays with the bin below it.
        counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
        shares.append((counts + 0.5) / (len(values) + 0.5 * len(counts)))
    a, b = shares
    return float(np.sum((b - a) * np.log(b / a)))


def class_psi(reference: np.ndarray, current: np.ndarray, classes: int) -> float:
    a, b = (
        (np.bincount(v, minlength=classes) + 0.5) / (len(v) + 0.5 * classes)
        for v in (reference, current)
    )
    return float(np.sum((b - a) * np.log(b / a)))


def class_p_value(reference: np.ndarray, current: np.ndarray, classes: int) -> float:
    """Chi-squared test on the predicted classes."""
    table = np.stack([np.bincount(v, minlength=classes) for v in (reference, current)])
    table = table[:, table.sum(axis=0) > 0]
    return 1.0 if table.shape[1] < 2 else float(chi2_contingency(table).pvalue)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def embedding_shift(reference: np.ndarray, current: np.ndarray) -> float:
    return float(1 - _unit(reference.mean(axis=0)) @ _unit(current.mean(axis=0)))


@dataclass(slots=True)
class Drift:
    psi: dict[str, float] = field(default_factory=dict)
    p_value: dict[str, float] = field(default_factory=dict)  # KS, or chi-squared for classes
    shift: float | None = None


def drift_of(model: str, ref_x: np.ndarray, ref_p: np.ndarray, x: np.ndarray, p: np.ndarray):
    """``p``: one row of class probabilities per prediction."""
    out = Drift()
    if model == "kt":
        columns = {name: (ref_x[:, i], x[:, i]) for i, name in enumerate(FEATURES)}
        columns["prediction"] = (ref_p[:, 1], p[:, 1])
    else:
        # 384 embedding columns say little one by one: compare closeness to the training centre.
        centre = _unit(ref_x.mean(axis=0))
        columns = {"centroid_similarity": (ref_x @ centre, x @ centre)}
        out.shift = embedding_shift(ref_x, x)
        ref_c, c = ref_p.argmax(axis=1), p.argmax(axis=1)
        out.psi["prediction"] = class_psi(ref_c, c, ref_p.shape[1])
        out.p_value["prediction"] = class_p_value(ref_c, c, ref_p.shape[1])
    # Small samples make PSI jump: fewer bins, so each holds enough rows.
    bins = 10 if len(x) >= 500 else 5
    for name, (a, b) in columns.items():
        out.psi[name] = psi(a, b, bins)
        out.p_value[name] = float(ks_2samp(a, b).pvalue)
    return out


def quality(model: str, labels: list[str], p: np.ndarray, classes: list[str]) -> float | None:
    """AUC for knowledge tracing, Macro-F1 for DIKW; None while it cannot be computed."""
    if model == "kt":
        y = np.array([int(v) for v in labels])
        return float(roc_auc_score(y, p[:, 1])) if len(set(labels)) == 2 else None
    predicted = np.array(classes)[p.argmax(axis=1)]
    return float(f1_score(labels, predicted, labels=sorted(set(labels)), average="macro"))


# --- one model's check ---------------------------------------------------------------------------


@dataclass(slots=True)
class Check:
    model: str
    rows: int
    labelled: int = 0
    version: str | None = None
    enough: bool = False
    drift: Drift | None = None
    metric: str = ""
    reference_metric: float | None = None
    delayed: dict[str, float] = field(default_factory=dict)  # model version -> metric
    reasons: list[str] = field(default_factory=list)  # why a retrain is proposed


def evaluate(
    model: str,
    rows: list[dict[str, Any]],
    reference: dict[str, Any],
    cfg: dict[str, Any],
) -> Check:
    name = "auc" if model == "kt" else "macro_f1"
    check = Check(model, len(rows), metric=name, reference_metric=reference["metric"])
    check.version = reference["version"]
    if not rows:
        return check
    classes = reference["classes"]
    x = np.array([vector(model, r["features"]) for r in rows], dtype=np.float64)
    p = np.array([probabilities(r["prediction"], classes) for r in rows])
    check.enough = len(rows) >= cfg["min_rows"]
    if check.enough:
        check.drift = drift = drift_of(model, reference["x"], reference["p"], x, p)
        for feature, score in sorted(drift.psi.items()):
            if score > cfg["max_psi"] and drift.p_value[feature] < 0.01:
                check.reasons.append(f"{feature}: PSI {score:.2f} is over {cfg['max_psi']}")
    labelled = np.array([r["label"] is not None for r in rows])
    check.labelled = int(labelled.sum())
    for version in sorted({r["model_version"] for r in rows}):
        mask = labelled & np.array([r["model_version"] == version for r in rows])
        if mask.sum() < cfg["min_labels"]:
            continue
        value = quality(model, [rows[i]["label"] for i in np.flatnonzero(mask)], p[mask], classes)
        if value is None:
            continue
        check.delayed[version] = value
        drop = reference["metric"] - value
        if version == check.version and drop > cfg["max_metric_drop"]:
            check.reasons.append(f"{name} fell {drop:.2f} below its test score")
    return check


def vector(model: str, features: dict[str, Any]) -> list[float]:
    return features["embedding"] if model == "dikw" else [features[f] for f in FEATURES]


def probabilities(prediction: dict[str, Any], classes: list[str]) -> list[float]:
    if "p" in prediction:  # knowledge tracing logs one number
        return [1 - prediction["p"], prediction["p"]]
    return [prediction["probabilities"][c] for c in classes]


def gauges(checks: list[Check]) -> dict[str, Any]:
    """What inference-service exposes to Prometheus."""
    drift, delayed = [], []
    for c in checks:
        if c.drift is not None:
            drift += [
                {"model": c.model, "feature": f, "score": round(s, 4)}
                for f, s in c.drift.psi.items()
            ]
            if c.drift.shift is not None:
                shift = round(c.drift.shift, 4)
                drift.append({"model": c.model, "feature": EMBEDDING_SHIFT, "score": shift})
        value = c.delayed.get(c.version or "")
        if value is not None and c.reference_metric is not None:
            for metric, v in ((c.metric, value), ("drop", c.reference_metric - value)):
                delayed.append({"model": c.model, "metric": metric, "value": round(v, 4)})
    return {"drift": drift, "delayed": delayed}


# --- services ------------------------------------------------------------------------------------


class Services:
    """core-service and inference-service with the MLOps key."""

    def __init__(self, core: httpx.Client, inference: httpx.Client) -> None:
        self.core = core
        self.inference = inference

    @classmethod
    def from_env(cls) -> "Services":
        headers = {"X-API-Key": os.environ["MLOPS_API_KEY"]}
        return cls(
            *(
                httpx.Client(base_url=os.environ.get(v, d), headers=headers, timeout=60)
                for v, d in (
                    ("CORE_URL", "http://core:8000"),
                    ("INFERENCE_URL", "http://inference:8000"),
                )
            )
        )

    def outcomes(self, since: float) -> list[dict[str, str]]:
        resp = self.core.get(
            "/internal/outcomes", params={"since": datetime.fromtimestamp(since, UTC).isoformat()}
        )
        return resp.raise_for_status().json()

    def put_labels(self, labels: list[dict[str, str]]) -> int:
        updated = 0
        for start in range(0, len(labels), 5000):
            body = {"labels": labels[start : start + 5000]}
            resp = self.inference.post("/admin/labels", json=body).raise_for_status()
            updated += resp.json()["updated"]
        return updated

    def predictions(self, model: str, since: float, simulated: bool) -> list[dict[str, Any]]:
        query = {"model": model, "since": since, "simulated": simulated, "limit": 20000}
        return self.inference.get("/admin/predictions", params=query).raise_for_status().json()

    def publish(self, report: dict[str, Any]) -> None:
        self.inference.post("/admin/monitoring", json=report).raise_for_status()


def load_reference(client, name: str) -> dict[str, Any] | None:
    from prizma_ml.registry import TEST_METRIC, alias

    champion = alias(client, name, "champion")
    if champion is None:
        return None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = client.download_artifacts(champion.run_id, "reference.npz", tmp)
        with np.load(Path(path)) as data:
            x, p, classes = data["x"], data["p"], [str(c) for c in data["classes"]]
    metric = client.get_run(champion.run_id).data.metrics[TEST_METRIC[name]]
    return {"x": x, "p": p, "classes": classes, "metric": metric, "version": str(champion.version)}


# --- commands ------------------------------------------------------------------------------------


def join_labels(services: Services, since: float) -> int:
    """Late labels: the next real answer tells whether the mastery prediction was right."""
    found = services.outcomes(since)
    labels = [{"id": o["prediction_id"], "label": o["label"]} for o in found]
    updated = services.put_labels(labels) if labels else 0
    print(f"{updated} labels joined out of {len(labels)} outcomes")
    return updated


def evidently_report(model: str, reference: dict[str, Any], rows: list[dict], path: Path) -> bool:
    """The browsable report; skipped where the ``monitoring`` extra is not installed."""
    try:
        import pandas as pd
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        return False

    def frame(x: np.ndarray, p: np.ndarray):
        if model == "kt":
            df = pd.DataFrame(x, columns=list(FEATURES))
            return df.assign(prediction=p[:, 1])
        centre = _unit(reference["x"].mean(axis=0))
        names = np.array(reference["classes"])
        return pd.DataFrame(
            {"centroid_similarity": x @ centre, "prediction": names[p.argmax(axis=1)]}
        )

    x = np.array([vector(model, r["features"]) for r in rows], dtype=np.float64)
    p = np.array([probabilities(r["prediction"], reference["classes"]) for r in rows])
    report = Report([DataDriftPreset(method="psi")])
    made = report.run(
        reference_data=frame(reference["x"], reference["p"]), current_data=frame(x, p)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    made.save_html(str(path))
    return True


def check(client, services: Services, simulated: bool, days: float = 7) -> list[Check]:
    cfg = params()["monitoring"]
    since = time.time() - days * DAY  # once: checking the first model takes a while
    checks = []
    for name in MODELS:
        reference = load_reference(client, name)
        if reference is None:
            print(f"{name}: no @champion, skipped")
            continue
        rows = services.predictions(name, since, simulated)
        result = evaluate(name, rows, reference, cfg)
        checks.append(result)
        if result.enough:
            suffix = "_simulated" if simulated else ""
            evidently_report(name, reference, rows, BUILD / "reports" / f"{name}{suffix}.html")
    services.publish(gauges(checks))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": time.time(), "simulated": simulated, "checks": [asdict(c) for c in checks]}
    REPORT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for c in checks:
        state = "; ".join(c.reasons) or ("ok" if c.enough else "too few predictions to judge")
        print(f"{c.model} v{c.version}: {c.rows} predictions, {c.labelled} labelled: {state}")
    return checks


SIMULATION = "simulation: "


def propose(client, report: dict[str, Any]) -> list[str]:
    """Tag the champion so the proposal shows in MLflow. A person retrains and promotes.
    A simulation never replaces or removes a proposal that real traffic made."""
    proposed = []
    for c in report["checks"]:
        tag = client.get_model_version(c["model"], c["version"]).tags.get("retrain_proposed")
        keep = report["simulated"] and tag is not None and not tag.startswith(SIMULATION)
        if c["reasons"]:
            reasons = "; ".join(c["reasons"])
            prefix = SIMULATION if report["simulated"] else ""
            if not keep:
                client.set_model_version_tag(
                    c["model"], c["version"], "retrain_proposed", (prefix + reasons)[:5000]
                )
            print(f"RETRAIN PROPOSED for {c['model']} v{c['version']}: {reasons}")
            print(f"  make retrain MODEL={c['model']} && make promote MODEL={c['model']}")
            proposed.append(c["model"])
        elif c["enough"] and not keep:
            client.delete_model_version_tag(c["model"], c["version"], "retrain_proposed")
    if not proposed:
        print("no retrain needed")
    return proposed


def main() -> int:
    from prizma_ml.registry import make_client

    parser = argparse.ArgumentParser(prog="python -m prizma_ml.monitor")
    parser.add_argument("command", choices=["labels", "check", "propose"])
    parser.add_argument("--simulated", action="store_true")
    parser.add_argument("--days", type=float, default=7)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    if args.command == "labels":
        join_labels(Services.from_env(), time.time() - args.days * DAY)
    elif args.command == "check":
        check(make_client(), Services.from_env(), args.simulated, args.days)
    else:
        propose(make_client(), json.loads(REPORT.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
