"""Review timing: half-life regression on Duolingo practice logs vs fixed Leitner intervals (F15).

python -m prizma_ml.review thin FILE  # keep one learner in ten of the full 361 MB download
python -m prizma_ml.review dataset    # DVC stage: features, split by time
python -m prizma_ml.review train      # DVC stage: fit, compare, export ONNX

After Settles and Meeder (2016): the chance of recall is 2 ** (-days / half_life), and the log of
the half-life is linear in the learner's record on the item. The model learns from the first 80%
of the weeks, and the frozen test set is the last 10%.
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from scipy.optimize import minimize

from prizma_common.reviews import FEATURES, MAX_HALF_LIFE, MIN_HALF_LIFE, TARGET_RECALL
from prizma_ml.paths import REVIEW_BUNDLE, REVIEW_DATASET, REVIEW_METRICS, REVIEW_RAW, params

KEEP_ONE_IN = 10
COLUMNS = ["p_recall", "timestamp", "delta", "user_id", "history_seen", "history_correct"]
LEITNER_DAYS = np.array([1.0, 3.0, 7.0, 14.0])
TRAIN_UNTIL, VAL_UNTIL = 0.8, 0.9
LOG_LOW, LOG_HIGH = np.log2(MIN_HALF_LIFE), np.log2(MAX_HALF_LIFE)

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "p_recall": pa.Column(float, pa.Check.in_range(0, 1)),
        "timestamp": pa.Column("int64", pa.Check.gt(0)),
        "delta": pa.Column("int64", pa.Check.gt(0)),  # seconds since the item was last practised
        "history_seen": pa.Column("int64", pa.Check.ge(1)),
        "history_correct": pa.Column("int64", pa.Check.ge(0)),
    },
    checks=pa.Check(lambda d: d["history_correct"] <= d["history_seen"]),
    strict=True,
)


def thin(source: Path) -> int:
    """Stream the download and keep whole learners, so no history is cut."""
    REVIEW_RAW.parent.mkdir(parents=True, exist_ok=True)
    partial, kept = REVIEW_RAW.with_suffix(".partial"), 0
    with (
        gzip.open(source, "rt", encoding="utf-8", newline="") as rows,
        gzip.open(partial, "wt", encoding="utf-8", newline="", compresslevel=5) as out,
    ):
        reader, writer = csv.reader(rows), csv.writer(out)
        header = next(reader)
        where = [header.index(c) for c in COLUMNS]  # a different file stops here
        user = header.index("user_id")
        writer.writerow(COLUMNS)
        chosen: dict[str, bool] = {}
        for row in reader:
            name = row[user]
            if name not in chosen:
                digest = hashlib.sha256(name.encode()).digest()
                chosen[name] = digest[0] * 256 + digest[1] < 65536 // KEEP_ONE_IN
            if chosen[name]:
                writer.writerow([row[i] for i in where])
                kept += 1
    partial.replace(REVIEW_RAW)
    print(f"{kept} rows of {sum(chosen.values())} learners kept")
    return 0


def dataset() -> None:
    raw = pd.read_csv(REVIEW_RAW, usecols=[c for c in COLUMNS if c != "user_id"])
    raw = RAW_SCHEMA.validate(raw).sort_values("timestamp", kind="stable", ignore_index=True)
    right = raw["history_correct"].to_numpy()
    wrong = raw["history_seen"].to_numpy() - right
    early, late = (raw["timestamp"].quantile(q) for q in (TRAIN_UNTIL, VAL_UNTIL))
    time = raw["timestamp"].to_numpy()
    split = np.where(time <= early, "train", np.where(time <= late, "val", "test"))
    REVIEW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        REVIEW_DATASET,
        x=np.sqrt(1 + np.stack([right, wrong], axis=1)).astype(np.float32),  # reviews.features
        days=(raw["delta"] / 86400).to_numpy(dtype=np.float32),
        y=raw["p_recall"].to_numpy(dtype=np.float32),
        split=split.astype(str),
    )
    print({s: int((split == s).sum()) for s in ("train", "val", "test")})


def load_split(name: str) -> dict[str, np.ndarray]:
    with np.load(REVIEW_DATASET) as data:
        mask = data["split"] == name
        return {k: data[k][mask].astype(float) for k in ("x", "days", "y")}


def recall(half_life: np.ndarray, days: np.ndarray) -> np.ndarray:
    return np.exp2(-days / half_life)


def mae(y: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.abs(y - predicted).mean())


def half_lives(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.exp2(np.clip(x @ weights[:-1] + weights[-1], LOG_LOW, LOG_HIGH))


def fit(data: dict[str, np.ndarray], l2: float) -> np.ndarray:
    """Least squares on the recall itself. The last weight is the intercept."""
    x, days, y = data["x"], data["days"], data["y"]

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        log_h = x @ w[:-1] + w[-1]
        inside = (log_h > LOG_LOW) & (log_h < LOG_HIGH)
        h = np.exp2(np.clip(log_h, LOG_LOW, LOG_HIGH))
        p = recall(h, days)
        gap = p - y
        # d p / d log2(h) = p * ln(2)^2 * days / h
        slope = 2 * gap * p * np.log(2) ** 2 * days / h * inside / len(y)
        gradient = np.append(slope @ x, slope.sum())
        gradient[:-1] += 2 * l2 * w[:-1]
        return float(np.mean(gap**2) + l2 * np.sum(w[:-1] ** 2)), gradient

    start = np.append(np.zeros(x.shape[1]), 3.0)  # everyone: 8 days
    return minimize(objective, start, jac=True, method="L-BFGS-B").x


def leitner_half_lives(x: np.ndarray) -> np.ndarray:
    """What the fixed steps assume: a card comes back just as recall reaches the target. Right
    minus wrong answers stand for the box, as in the paper."""
    right, wrong = np.rint(x.T**2 - 1)
    box = np.clip(right - wrong, 1, len(LEITNER_DAYS)).astype(int)
    return LEITNER_DAYS[box - 1] / -np.log2(TARGET_RECALL)


def baselines(data: dict[str, np.ndarray], mean_recall: float) -> dict[str, float]:
    """``average``: the same mean recall for everyone, which knows nothing about memory."""
    return {
        "leitner": mae(data["y"], recall(leitner_half_lives(data["x"]), data["days"])),
        "average": mae(data["y"], np.full(len(data["y"]), mean_recall)),
    }


def export_bundle(weights: np.ndarray) -> dict:
    from onnx import TensorProto, checker, helper, numpy_helper

    def constant(name: str, value) -> object:
        return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "w"], ["weighted"]),
            helper.make_node("Add", ["weighted", "b"], ["log_h"]),
            helper.make_node("Clip", ["log_h", "low", "high"], ["clipped"]),
            helper.make_node("Pow", ["two", "clipped"], ["half_life_days"]),
        ],
        "half_life",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, len(FEATURES)])],
        [helper.make_tensor_value_info("half_life_days", TensorProto.FLOAT, [None, 1])],
        [
            constant("w", weights[:-1, None]),
            constant("b", weights[-1:]),
            constant("low", LOG_LOW),
            constant("high", LOG_HIGH),
            constant("two", 2),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="prizma", ir_version=8
    )
    checker.check_model(model)
    onx = model.SerializeToString()
    REVIEW_BUNDLE.mkdir(parents=True, exist_ok=True)
    (REVIEW_BUNDLE / "model.onnx").write_bytes(onx)
    meta = {
        "classes": ["half_life_days"],
        "features": list(FEATURES),
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
        "signature": {
            "inputs": [{"name": "X", "type": "float32", "shape": [-1, len(FEATURES)]}],
            "outputs": [{"name": "half_life_days", "type": "float32", "shape": [-1, 1]}],
        },
    }
    (REVIEW_BUNDLE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def train() -> dict:
    data, val = load_split("train"), load_split("val")
    weights = fit(data, params()["review"]["l2"])
    meta = export_bundle(weights)
    found = half_lives(weights, val["x"])
    metrics = {
        "val_mae": round(mae(val["y"], recall(found, val["days"])), 4),
        **{
            f"baseline_{k}_val_mae": round(v, 4)
            for k, v in baselines(val, float(data["y"].mean())).items()
        },
        "weights": {
            n: round(float(w), 4) for n, w in zip((*FEATURES, "bias"), weights, strict=True)
        },
        "median_half_life_days": round(float(np.median(found)), 1),
        "rows": {s: len(load_split(s)["y"]) for s in ("train", "val", "test")},
        "onnx_sha256": meta["onnx_sha256"],
    }
    REVIEW_METRICS.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(metrics, indent=1))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.review")
    parser.add_argument("command", choices=["thin", "dataset", "train"])
    parser.add_argument("file", type=Path, nargs="?", help="the download, for `thin`")
    args = parser.parse_args()
    if args.command == "thin":
        raise SystemExit(thin(args.file) if args.file else "thin needs the downloaded file")
    dataset() if args.command == "dataset" else train()
