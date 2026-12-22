"""The real int8 models (skipped when `make models` has not been run)."""

from pathlib import Path

import numpy as np
import pytest

from inference_service.onnx_models import NLI_LABELS, Embedder, NliModel

MODELS = Path(__file__).resolve().parents[3] / "models"
pytestmark = pytest.mark.skipif(
    not (MODELS / "nli" / "tokenizer.json").exists(), reason="run scripts/fetch_models.py"
)


@pytest.fixture(scope="module")
def embedder():
    return Embedder(MODELS / "embedder")


def test_similar_sentences_are_close(embedder):
    v = embedder.embed(
        ["Water evaporates from the ocean.", "Ocean water turns into vapour.", "Tax rates rose."]
    )
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > 0.7
    assert v[0] @ v[2] < 0.3


def test_the_end_of_a_long_text_counts(embedder):
    start = "The water cycle moves water around the planet. " * 30  # over one window
    a, b = embedder.embed([start, start + "Taxes and inflation shape the economy. " * 30])
    assert a @ b < 0.97


def test_nli_labels_match_the_model():
    premise = "Plants use sunlight to turn water and carbon dioxide into sugar."
    probs = NliModel(MODELS / "nli").predict(
        [(premise, "Plants make sugar using light."), (premise, "Plants do not need light.")]
    )
    assert [NLI_LABELS[i] for i in probs.argmax(axis=1)] == ["entailment", "contradiction"]
