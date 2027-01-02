"""Open-answer grader: ASAP-SAS -> features -> logistic regression vs TF-IDF cosine.

python -m prizma_ml.grade fetch    # download the scored answers, checked by sha256
python -m prizma_ml.grade dataset  # DVC stage: answers, references, embeddings -> features
python -m prizma_ml.grade train    # DVC stage: cross-validate by question, export ONNX

Three whole questions are the frozen test set. Every score is the quadratic weighted kappa of one
question the model never saw, averaged over questions, because every question in Prizma is new.
The data has no model answers, so each answer is compared with one to three answers that both
raters gave full marks.
"""

import argparse
import hashlib
import json
import re
import zipfile
from xml.etree import ElementTree

import httpx
import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prizma_common.grading import FEATURES, GRADES, MAX_REFERENCES, features
from prizma_ml.paths import (
    GRADE_BUNDLE,
    GRADE_DATASET,
    GRADE_METRICS,
    GRADE_RAW,
    MANIFEST,
    MODELS,
    params,
)

TEST_QUESTIONS = 3
REFERENCE_POOL = 12  # full-mark answers of ordinary length to draw references from
MAX_SHEET_BYTES = 50 * 1024 * 1024

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "id": pa.Column(int, unique=True),
        "question": pa.Column(int, pa.Check.in_range(1, 10)),
        "score1": pa.Column(int, pa.Check.in_range(0, 3)),
        "score2": pa.Column(int, pa.Check.in_range(0, 3)),
        "text": pa.Column(str, pa.Check.str_length(min_value=1)),
    },
    strict=True,
)
FEATURES_SCHEMA = pa.DataFrameSchema(
    {
        name: pa.Column(
            float,
            pa.Check.in_range(-1.01, 1.01) if name == "closeness" else pa.Check.in_range(0, 1),
        )
        for name in FEATURES
    },
    strict=True,
)


def fetch() -> int:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))["open_answers"]
    if (
        GRADE_RAW.exists()
        and hashlib.sha256(GRADE_RAW.read_bytes()).hexdigest() == source["sha256"]
    ):
        print("present")
        return 0
    data = httpx.get(source["source_url"], follow_redirects=True, timeout=300).content
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        print("sha256 mismatch, not saved")
        return 1
    GRADE_RAW.parent.mkdir(parents=True, exist_ok=True)
    GRADE_RAW.write_bytes(data)
    return 0


def read_sheet(path) -> pd.DataFrame:
    """The first sheet of an .xlsx: a zip of XML, so no Excel library is needed."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as book:
        if sum(i.file_size for i in book.infolist()) > MAX_SHEET_BYTES:
            raise ValueError("the workbook is larger than expected")
        # The file is checked by sha256 before it gets here.
        strings = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))  # noqa: S314
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))  # noqa: S314
    shared = ["".join(t.text or "" for t in item.iter(f"{ns}t")) for item in strings]
    rows = []
    for row in sheet.iter(f"{ns}row"):
        cells = {}
        for cell in row.iter(f"{ns}c"):
            value = cell.find(f"{ns}v")
            if value is not None and value.text is not None:
                column = re.match(r"[A-Z]+", cell.get("r", "")).group()
                cells[column] = shared[int(value.text)] if cell.get("t") == "s" else value.text
        rows.append(cells)
    return pd.DataFrame(rows[1:]).rename(columns=rows[0])


def load_raw() -> pd.DataFrame:
    sheet = read_sheet(GRADE_RAW)
    names = {
        "Id": "id",
        "EssaySet": "question",
        "Score1": "score1",
        "Score2": "score2",
        "EssayText": "text",
    }
    raw = sheet[list(names)].rename(columns=names).dropna()
    raw = raw.astype({"id": int, "question": int, "score1": int, "score2": int})
    return RAW_SCHEMA.validate(raw).reset_index(drop=True)


def grade_of(raw: pd.DataFrame, rater: str = "score1") -> np.ndarray:
    """0 wrong, 2 full marks, 1 anything between: some questions go to 2 points, others to 3."""
    best = raw.groupby("question")["score1"].transform("max")
    return np.where(raw[rater] == 0, 0, np.where(raw[rater] >= best, 2, 1))


def held_out_questions(questions, seed: int) -> set[int]:
    """Chosen by a hash, before looking at any score."""
    unique = sorted({int(q) for q in questions})
    order = sorted(unique, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
    return set(order[:TEST_QUESTIONS])


def sample(raw: pd.DataFrame, per_question: int, rng: np.random.Generator) -> pd.DataFrame:
    shuffled = raw.iloc[rng.permutation(len(raw))]
    picked = shuffled.groupby("question").head(per_question)
    return picked.sort_values("id").reset_index(drop=True)


def pick_references(df: pd.DataFrame, rng: np.random.Generator) -> list[list[int]]:
    """Per answer, one to three other answers both raters gave full marks. The number varies
    because it does in use."""
    size = df["text"].str.split().str.len().to_numpy()
    best = (df["grade"] == 2) & (df["score1"] == df["score2"])
    pools = {}
    for question, group in df[best].groupby("question"):
        rows = group.index.to_numpy()
        near = np.abs(size[rows] - np.median(size[rows]))
        pools[question] = rows[np.argsort(near, kind="stable")][:REFERENCE_POOL]
    out = []
    for i, question in enumerate(df["question"]):
        pool = pools[question][pools[question] != i]
        count = min(rng.integers(1, MAX_REFERENCES + 1), len(pool))
        out.append(rng.choice(pool, count, replace=False).tolist())
    return out


def tfidf_closeness(texts: pd.Series, train: np.ndarray, references: list[list[int]]) -> np.ndarray:
    """The baseline's only feature. The vocabulary comes from the training questions."""
    m = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(texts[train]).transform(texts)
    return np.array([(m[i] @ m[r].T).max() for i, r in enumerate(references)], dtype=np.float32)


def dataset(embedder=None) -> None:
    from inference_service.onnx_models import Embedder

    cfg, seed = params()["grade"], params()["seed"]
    rng = np.random.default_rng(seed)
    raw = load_raw()
    raw["grade"], raw["second"] = grade_of(raw), grade_of(raw, "score2")
    df = sample(raw, cfg["per_question"], rng)
    references = pick_references(df, rng)
    vectors = (embedder or Embedder(MODELS / "embedder")).embed(df["text"].tolist())
    x = np.array(
        [
            features(text, df["text"][refs].tolist(), (vectors[refs] @ vectors[i]).tolist())
            for i, (text, refs) in enumerate(zip(df["text"], references, strict=True))
        ],
        dtype=np.float32,
    )
    FEATURES_SCHEMA.validate(pd.DataFrame(x.astype(float), columns=list(FEATURES)))
    held_out = held_out_questions(df["question"], seed)
    split = np.where(df["question"].isin(held_out), "test", "train")
    GRADE_DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        GRADE_DATASET,
        x=x,
        y=df["grade"].to_numpy(dtype=np.int8),
        question=df["question"].to_numpy(dtype=np.int16),
        split=split.astype(str),
        tfidf=tfidf_closeness(df["text"], split == "train", references),
        second=df["second"].to_numpy(dtype=np.int8),
    )
    print({s: int((split == s).sum()) for s in ("train", "test")}, f"test questions={held_out}")


def load_split(name: str) -> dict[str, np.ndarray]:
    with np.load(GRADE_DATASET) as data:
        mask = data["split"] == name
        return {k: data[k][mask] for k in data.files if k != "split"}


def kappa(y: np.ndarray, predicted: np.ndarray) -> float:
    labels = list(range(len(GRADES)))
    return float(cohen_kappa_score(y, predicted, weights="quadratic", labels=labels))


def mean_kappa(y: np.ndarray, predicted: np.ndarray, question: np.ndarray) -> float:
    found = [kappa(y[question == q], predicted[question == q]) for q in np.unique(question)]
    return float(np.mean(found))


def _weights(y: np.ndarray, question: np.ndarray) -> np.ndarray:
    """Every grade of every question counts the same: two of them have 80% wrong answers."""
    _, group, count = np.unique(
        np.stack([question, y]), axis=1, return_inverse=True, return_counts=True
    )
    w = 1 / count[group.ravel()]
    return w / w.mean()


def fit(x: np.ndarray, y: np.ndarray, question: np.ndarray, c: float, seed: int):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=1000, random_state=seed)
    )
    return model.fit(x, y, logisticregression__sample_weight=_weights(y, question))


def cross_validate(x, y, question, c: float, seed: int) -> float:
    """Leave one question out."""
    predicted = np.empty(len(y), dtype=int)
    for q in np.unique(question):
        out = question == q
        predicted[out] = fit(x[~out], y[~out], question[~out], c, seed).predict(x[out])
    return mean_kappa(y, predicted, question)


def export_bundle(model) -> dict:
    from skl2onnx import to_onnx

    probe = np.zeros((1, len(FEATURES)), dtype=np.float32)
    onx = to_onnx(model, probe, options={id(model): {"zipmap": False}}).SerializeToString()
    GRADE_BUNDLE.mkdir(parents=True, exist_ok=True)
    (GRADE_BUNDLE / "model.onnx").write_bytes(onx)
    meta = {
        "classes": list(GRADES),
        "features": list(FEATURES),
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
        "signature": {
            "inputs": [{"name": "X", "type": "float32", "shape": [-1, len(FEATURES)]}],
            "outputs": [{"name": "probabilities", "type": "float32", "shape": [-1, len(GRADES)]}],
        },
    }
    (GRADE_BUNDLE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def train() -> dict:
    cfg, seed = params()["grade"], params()["seed"]
    data = load_split("train")
    x, y, question = data["x"], data["y"], data["question"]
    grid = {c: cross_validate(x, y, question, c, seed) for c in cfg["c_grid"]}
    best = max(grid, key=lambda c: (round(grid[c], 3), -c))  # tie: the more regularised model
    model = fit(x, y, question, best, seed)
    meta = export_bundle(model)
    metrics = {
        "cv_qwk": round(grid[best], 4),
        "baseline_cv_qwk": round(cross_validate(data["tfidf"][:, None], y, question, 1.0, seed), 4),
        "raters_qwk": round(mean_kappa(y, data["second"], question), 4),
        "best_c": best,
        "grid": {str(c): round(s, 4) for c, s in grid.items()},
        "weights": {
            name: [round(float(w), 2) for w in column]
            for name, column in zip(FEATURES, model[-1].coef_.T, strict=True)
        },
        "rows": {s: len(load_split(s)["y"]) for s in ("train", "test")},
        "onnx_sha256": meta["onnx_sha256"],
    }
    GRADE_METRICS.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(metrics, indent=1))
    return metrics


def baseline_grades(test: dict[str, np.ndarray]) -> np.ndarray:
    data = load_split("train")
    model = fit(data["tfidf"][:, None], data["y"], data["question"], 1.0, params()["seed"])
    return model.predict(test["tfidf"][:, None])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m prizma_ml.grade")
    parser.add_argument("command", choices=["fetch", "dataset", "train"])
    command = parser.parse_args().command
    if command == "fetch":
        raise SystemExit(fetch())
    dataset() if command == "dataset" else train()
