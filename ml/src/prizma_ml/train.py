"""DVC stage: train the DIKW tagger, compare with baselines on validation, export the bundle.

The test set is not touched here: only ``promote`` scores it.
"""

import hashlib
import json

import numpy as np
from skl2onnx import to_onnx
from sklearn.linear_model import LogisticRegression

from inference_service.onnx_models import EMBEDDING_DIM, Embedder
from prizma_ml.evaluate import confusion, macro_f1, rule_baseline
from prizma_ml.paths import BUNDLE, DATASET, METRICS, MODELS, params, read_rows


def fit(x: np.ndarray, y: np.ndarray, c: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed).fit(
        x, y
    )


def export_bundle(model: LogisticRegression, embedder_version: str) -> dict:
    onx = to_onnx(
        model,
        np.zeros((1, EMBEDDING_DIM), dtype=np.float32),
        options={id(model): {"zipmap": False}},
    ).SerializeToString()
    BUNDLE.mkdir(parents=True, exist_ok=True)
    (BUNDLE / "model.onnx").write_bytes(onx)
    meta = {
        "classes": [str(c) for c in model.classes_],
        "embedder": embedder_version,
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
        "signature": {
            "inputs": [{"name": "X", "type": "float32", "shape": [-1, EMBEDDING_DIM]}],
            "outputs": [{"name": "probabilities", "type": "float32", "shape": [-1, 4]}],
        },
    }
    (BUNDLE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def train(embedder=None) -> dict:
    cfg = params()
    df = read_rows(DATASET)
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    embedder = embedder or Embedder(MODELS / "embedder")
    x_tr, x_va = embedder.embed(tr["text"].tolist()), embedder.embed(va["text"].tolist())
    y_tr, y_va = tr["label"].to_numpy(dtype=str), va["label"].to_numpy(dtype=str)

    majority = str(tr["label"].mode()[0])
    baselines = {
        "majority": macro_f1(y_va, np.full(len(y_va), majority)),
        "rules": macro_f1(y_va, rule_baseline(va["text"])),
    }
    models = {c: fit(x_tr, y_tr, c, cfg["seed"]) for c in cfg["train"]["c_grid"]}
    scores = {c: macro_f1(y_va, m.predict(x_va)) for c, m in models.items()}
    best = max(scores, key=lambda c: (scores[c], -c))  # tie: the more regularised model
    meta = export_bundle(models[best], embedder.version)
    metrics = {
        "val_macro_f1": round(scores[best], 4),
        "train_macro_f1": round(macro_f1(y_tr, models[best].predict(x_tr)), 4),
        "baseline_majority_macro_f1": round(baselines["majority"], 4),
        "baseline_rules_macro_f1": round(baselines["rules"], 4),
        "best_c": best,
        "majority_class": majority,
        "rows": {s: int(n) for s, n in df["split"].value_counts().items()},
        "grid": {str(c): round(s, 4) for c, s in scores.items()},
        "confusion": confusion(y_va, models[best].predict(x_va)),
        "onnx_sha256": meta["onnx_sha256"],
    }
    METRICS.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=1))
    return metrics


if __name__ == "__main__":
    train()
