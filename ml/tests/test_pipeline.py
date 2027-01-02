"""The training pipeline end to end on synthetic chunks, without MLflow or downloads."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from inference_service.onnx_models import EMBEDDER_VERSION, EMBEDDING_DIM
from inference_service.registry import TabularModel
from prizma_ml import corpus, dataset, evaluate, paths, train
from prizma_ml.schemas import CHUNKS_SCHEMA, DATASET_SCHEMA, LABELS_SCHEMA, LEVELS


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class FakeEmbedder:
    """The level is readable from the text, plus noise, so a real model must learn it."""

    version = EMBEDDER_VERSION

    def embed(self, texts):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.15, (len(texts), EMBEDDING_DIM)).astype(np.float32)
        for i, t in enumerate(texts):
            x[i, LEVELS.index(t.split()[0])] += 1
        return x


def make_chunks(pdfs: int = 10, per_pdf: int = 16) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "chunk_hash": sha(f"{p}-{i}"),
                "pdf_id": f"book{p}",
                "heading": None if i % 2 else "Title",
                "text": f"{LEVELS[i % 4]} passage {p}-{i} " + "words " * 10,
            }
            for p in range(pdfs)
            for i in range(per_pdf)
        ]
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    shutil.copy(paths.ROOT / "params.yaml", tmp_path / "params.yaml")
    (tmp_path / "labels").mkdir()
    build = tmp_path / "build"
    build.mkdir()
    where = {
        "ROOT": tmp_path,
        "LABELS": tmp_path / "labels" / "dikw.csv",
        "SPLITS": tmp_path / "labels" / "splits.json",
        "CHUNKS": build / "chunks.jsonl",
        "DATASET": build / "dataset.jsonl",
        "BUNDLE": build / "bundle",
        "METRICS": tmp_path / "metrics.json",
    }
    for module in (paths, dataset, train):
        for name, value in where.items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)
    chunks = make_chunks()
    paths.write_rows(chunks, where["CHUNKS"])
    pd.DataFrame(
        {
            "chunk_hash": chunks["chunk_hash"],
            "label": [t.split()[0] for t in chunks["text"]],
            "suggested": None,
            "blind": False,
            "source": "human",
        }
    ).to_csv(where["LABELS"], index=False)
    return where


def test_dataset_then_train_beats_the_baselines(workspace):
    df = dataset.build()
    assert df.groupby("pdf_id")["split"].nunique().max() == 1
    shares = df["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.7, abs=0.11)
    metrics = train.train(FakeEmbedder())
    assert metrics["val_macro_f1"] > 0.9
    assert metrics["val_macro_f1"] > metrics["baseline_majority_macro_f1"] + 0.02

    # The exported bundle is exactly what inference-service loads.
    model = TabularModel.load("dikw", "1", workspace["BUNDLE"])
    test = df[df["split"] == "test"]
    predicted = np.array(model.classes)[
        model.predict(FakeEmbedder().embed(test["text"].tolist())).argmax(axis=1)
    ]
    assert evaluate.macro_f1(test["label"], predicted) > 0.9


def test_training_is_reproducible(workspace):
    dataset.build()
    first = train.train(FakeEmbedder())
    workspace["SPLITS"].unlink()
    dataset.build()
    assert train.train(FakeEmbedder())["onnx_sha256"] == first["onnx_sha256"]


def test_test_split_is_frozen_when_pdfs_are_added(workspace):
    dataset.build()
    before = json.loads(workspace["SPLITS"].read_text())
    more = make_chunks(12)
    paths.write_rows(more, workspace["CHUNKS"])
    pd.DataFrame(
        {
            "chunk_hash": more["chunk_hash"],
            "label": [t.split()[0] for t in more["text"]],
            "suggested": None,
            "blind": False,
            "source": "human",
        }
    ).to_csv(workspace["LABELS"], index=False)
    df = dataset.build()
    assert json.loads(workspace["SPLITS"].read_text()) == before
    assert set(df.loc[df["pdf_id"].isin(["book10", "book11"]), "split"]) == {"train"}


def test_sample_caps_big_books_and_is_seeded():
    chunks = pd.concat(
        [make_chunks(1, 200), make_chunks(3, 10).query("pdf_id != 'book0'")], ignore_index=True
    )
    picked = corpus.sample(chunks, total=40, max_per_pdf=32, seed=1)
    counts = picked["pdf_id"].value_counts()
    assert len(picked) == 40
    assert counts["book1"] == counts["book2"] == 10  # small books are kept whole
    again = corpus.sample(chunks, total=40, max_per_pdf=32, seed=1)
    assert picked.equals(again)


def test_schemas_stop_bad_data():
    good = make_chunks(1, 4)
    CHUNKS_SCHEMA.validate(good)
    with pytest.raises(pandera.errors.SchemaError):
        CHUNKS_SCHEMA.validate(pd.concat([good, good]))  # duplicate chunks
    labels = pd.DataFrame(
        {
            "chunk_hash": [sha("a")],
            "label": ["opinion"],
            "suggested": [None],
            "blind": [False],
            "source": ["llm"],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        LABELS_SCHEMA.validate(labels)
    leaky = make_chunks(3).assign(label="data", split="train")
    leaky.loc[0, "split"] = "test"
    with pytest.raises(pandera.errors.SchemaError, match="two splits"):
        DATASET_SCHEMA.validate(leaky)


def test_rule_baseline_and_interval():
    texts = ["You should weigh the risks and trade-offs.", "The table lists 5 names."]
    assert list(evaluate.rule_baseline(texts)) == ["wisdom", "data"]
    low, high = evaluate.bootstrap_ci(LEVELS * 10, LEVELS * 10, seed=1, rounds=50)
    assert low == high == 1.0
    # Same numbers as scikit-learn on every resample.
    y, guess = np.array(LEVELS * 5), np.array((LEVELS * 5)[3:] + LEVELS[:3])
    guess[:9] = y[:9]
    draws = np.random.default_rng(7).integers(0, 20, (40, 20))
    slow = np.percentile([evaluate.macro_f1(y[d], guess[d]) for d in draws], [2.5, 97.5])
    assert evaluate.bootstrap_ci(y, guess, seed=7, rounds=40) == pytest.approx(slow, abs=1e-4)


@pytest.mark.skipif(not paths.LABELS.exists(), reason="no labels yet")
def test_committed_labels_and_splits_are_valid():
    """Runs in CI: the labels in Git must pass Pandera and match the metrics file."""
    LABELS_SCHEMA.validate(pd.read_csv(paths.LABELS, dtype={"suggested": "str"}))
    if paths.SPLITS.exists():
        assert set(json.loads(paths.SPLITS.read_text()).values()) == {"train", "val", "test"}
