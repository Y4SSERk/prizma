"""Knowledge tracing: ASSISTments 2009 -> features -> LightGBM vs logistic regression.

python -m prizma_ml.kt fetch    # download the official corrected file, checked by sha256
python -m prizma_ml.kt dataset  # DVC stage: one row per answer, features from earlier answers only
python -m prizma_ml.kt train    # DVC stage: baseline + candidates on validation, export ONNX

Students are split 70/15/15 by a hash of their id, so the frozen test set holds only students never
seen in training; inside a student, every feature comes from answers given before the predicted one.
The file has no timestamps, so "time since the last attempt" is counted in answers.
"""

import argparse
import hashlib
import json

import httpx
import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prizma_common.kt import DEFAULT_PRIOR, FEATURES, MONOTONE, Learner, skill_prior
from prizma_ml.paths import KT_BUNDLE, KT_DATASET, KT_METRICS, KT_RAW, MANIFEST, params

MODEL_NAME = "kt"
CLASSES = ["incorrect", "correct"]
SPLIT_NAMES = ("train", "val", "test")

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "order_id": pa.Column(int, unique=True),
        "user_id": pa.Column(int),
        "correct": pa.Column(int, pa.Check.isin([0, 1])),
        "skill_id": pa.Column(str, pa.Check.str_length(min_value=1)),
    },
    strict=True,
)
FEATURES_SCHEMA = pa.DataFrameSchema(
    {
        name: pa.Column(
            float,
            pa.Check.in_range(-10, 10) if name == "skill_streak" else pa.Check.in_range(0, 15),
        )
        for name in FEATURES
    },
    strict=True,
)


def fetch() -> int:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))["knowledge_tracing"]
    if KT_RAW.exists() and hashlib.sha256(KT_RAW.read_bytes()).hexdigest() == source["sha256"]:
        print("present")
        return 0
    data = httpx.get(source["source_url"], follow_redirects=True, timeout=300).content
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        print("sha256 mismatch, not saved")
        return 1
    KT_RAW.parent.mkdir(parents=True, exist_ok=True)
    KT_RAW.write_bytes(data)
    return 0


def split_of(user_id: int, seed: int) -> str:
    """Stable per student: adding data never moves anyone into or out of the test set."""
    digest = hashlib.sha256(f"{seed}:{user_id}".encode()).digest()
    share = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if share < 0.70 else "val" if share < 0.85 else "test"


def load_raw() -> pd.DataFrame:
    columns = ["order_id", "user_id", "correct", "skill_id", "original"]
    raw = pd.read_csv(KT_RAW, encoding="latin-1", usecols=columns, low_memory=False)
    # Scaffolding rows are the tutor's hints after a mistake, not independent answers.
    raw = raw[(raw["original"] == 1) & raw["skill_id"].notna()].drop(columns="original")
    raw["skill_id"] = raw["skill_id"].astype(str)
    return RAW_SCHEMA.validate(raw).sort_values("order_id", ignore_index=True)


def build_features(raw: pd.DataFrame, splits: np.ndarray) -> np.ndarray:
    """Replay each student's answers in order. Priors come from training students only."""
    train = raw[splits == "train"]
    stats = train.groupby("skill_id")["correct"].agg(["sum", "count"])
    priors = {s: skill_prior(int(c), int(n)) for s, c, n in stats.itertuples()}
    x = np.empty((len(raw), len(FEATURES)), dtype=np.float32)
    learners: dict[int, Learner] = {}
    rows = zip(raw["user_id"], raw["skill_id"], raw["correct"], strict=True)
    for i, (user, skill, correct) in enumerate(rows):
        learner = learners.setdefault(user, Learner())
        x[i] = learner.features(skill, priors.get(skill, DEFAULT_PRIOR))
        learner.observe(skill, bool(correct))
    return x


def dataset() -> None:
    raw = load_raw()
    seed = params()["seed"]
    by_user = {int(u): split_of(int(u), seed) for u in raw["user_id"].unique()}
    splits = raw["user_id"].map(by_user).to_numpy(dtype=str)
    x = build_features(raw, splits)
    FEATURES_SCHEMA.validate(pd.DataFrame(x.astype(float), columns=list(FEATURES)))
    KT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KT_DATASET, x=x, y=raw["correct"].to_numpy(dtype=np.int8), split=splits)
    print({s: int((splits == s).sum()) for s in SPLIT_NAMES}, f"students={len(by_user)}")


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(KT_DATASET) as data:
        mask = data["split"] == name
        return data["x"][mask], data["y"][mask]


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p))}


def baseline(x: np.ndarray) -> np.ndarray:
    """Per-concept historical accuracy: the share correct among other students."""
    return x[:, FEATURES.index("skill_prior")]


def fit_lightgbm(x, y, x_va, y_va, cfg: dict, seed: int):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        n_estimators=cfg["max_trees"],
        learning_rate=cfg["learning_rate"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        monotone_constraints=list(MONOTONE),
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=4,
        verbose=-1,
    )
    return model.fit(
        x, y, eval_X=x_va, eval_y=y_va, callbacks=[lgb.early_stopping(30, verbose=False)]
    )


def to_onnx_bytes(model) -> bytes:
    from skl2onnx import to_onnx

    sample = np.zeros((1, len(FEATURES)), dtype=np.float32)
    if model.__class__.__name__ == "LGBMClassifier":
        from onnxmltools import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType

        onx = convert_lightgbm(
            model,
            name="kt",  # the default is a random id, which would change the file hash every run
            initial_types=[("X", FloatTensorType([None, len(FEATURES)]))],
            zipmap=False,
            target_opset=15,
        )
    else:
        onx = to_onnx(model, sample, options={id(model): {"zipmap": False}})
    return onx.SerializeToString()


def export_bundle(model) -> dict:
    onx = to_onnx_bytes(model)
    KT_BUNDLE.mkdir(parents=True, exist_ok=True)
    (KT_BUNDLE / "model.onnx").write_bytes(onx)
    meta = {
        "classes": CLASSES,
        "features": list(FEATURES),
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
        "signature": {
            "inputs": [{"name": "X", "type": "float32", "shape": [-1, len(FEATURES)]}],
            "outputs": [{"name": "probabilities", "type": "float32", "shape": [-1, 2]}],
        },
    }
    (KT_BUNDLE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def train() -> dict:
    cfg = params()
    (x, y), (x_va, y_va) = load_split("train"), load_split("val")
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(x, y)
    models = {"logreg": logreg, "lightgbm": fit_lightgbm(x, y, x_va, y_va, cfg["kt"], cfg["seed"])}
    val = {name: scores(y_va, m.predict_proba(x_va)[:, 1]) for name, m in models.items()}
    best = max(val, key=lambda name: val[name]["auc"])
    meta = export_bundle(models[best])
    metrics = {
        "model": best,
        "val_auc": round(val[best]["auc"], 4),
        "val_log_loss": round(val[best]["log_loss"], 4),
        **{f"{n}_val_auc": round(s["auc"], 4) for n, s in val.items()},
        **{f"baseline_val_{k}": round(v, 4) for k, v in scores(y_va, baseline(x_va)).items()},
        "trees": int(models["lightgbm"].best_iteration_ or 0),
        "rows": {s: len(load_split(s)[1]) for s in SPLIT_NAMES},
        "onnx_sha256": meta["onnx_sha256"],
    }
    KT_METRICS.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(metrics, indent=1))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.kt")
    parser.add_argument("command", choices=["fetch", "dataset", "train"])
    command = parser.parse_args().command
    if command == "fetch":
        raise SystemExit(fetch())
    dataset() if command == "dataset" else train()
