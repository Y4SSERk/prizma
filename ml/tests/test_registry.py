"""Promotion gates and rollback against an in-memory registry."""

import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from inference_service.onnx_models import EMBEDDER_VERSION, EMBEDDING_DIM
from prizma_ml import registry, train
from prizma_ml.paths import write_rows
from prizma_ml.registry import check_gates
from prizma_ml.schemas import LEVELS

GATES = {"min_gain_over_baseline": 0.02, "max_p95_ms": 100}


@pytest.mark.parametrize(
    ("challenger", "baseline", "champion", "p95", "passes"),
    [
        (0.70, 0.50, None, 1, True),
        (0.70, 0.50, 0.69, 1, True),
        (0.51, 0.50, None, 1, False),  # under 2 points over the baseline
        (0.70, 0.50, 0.70, 1, False),  # a tie does not replace the champion
        (0.70, 0.50, None, 101, False),
    ],
)
def test_gates(challenger, baseline, champion, p95, passes):
    assert (check_gates(challenger, baseline, champion, p95, GATES) == []) is passes


class Embedder:
    version = EMBEDDER_VERSION

    def embed(self, texts):
        x = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            x[i, LEVELS.index(t.split()[0])] = 1
        return x


class FakeClient:
    def __init__(self) -> None:
        self.bundles, self.aliases, self.logged = {}, {}, []

    def get_registered_model(self, name):
        return SimpleNamespace(aliases=self.aliases)

    def get_model_version(self, name, version):
        return SimpleNamespace(version=version, run_id=f"run{version}")

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def download_artifacts(self, run_id, path, dst):
        return shutil.copytree(self.bundles[run_id[3:]], f"{dst}/{path}")

    def log_dict(self, run_id, value, path):
        self.logged.append(value)

    def log_metric(self, *args):
        pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    rows = [
        {
            "chunk_hash": f"{n:064x}",
            "pdf_id": split,
            "heading": None,
            "text": f"{LEVELS[n % 4]} " + "neutral filler " * 5,
            "label": LEVELS[n % 4],
            "split": split,
        }
        for n, split in enumerate(["train"] * 24 + ["val"] * 8 + ["test"] * 12)
    ]
    path = tmp_path / "dataset.jsonl"
    write_rows(pd.DataFrame(rows), path)
    monkeypatch.setattr(registry, "DATASET", path)
    client = FakeClient()
    x = np.eye(EMBEDDING_DIM, dtype=np.float32)[[0, 1, 2, 3] * 5]
    for version, names in (("1", LEVELS), ("2", LEVELS), ("9", LEVELS[::-1])):
        monkeypatch.setattr(train, "BUNDLE", tmp_path / version)
        train.export_bundle(train.fit(x, np.array(names * 5), 10, 0), EMBEDDER_VERSION)
        client.bundles[version] = tmp_path / version
    return client


def test_promote_then_refuse_a_tie_then_rollback(client):
    client.aliases = {"challenger": "1"}
    assert registry.promote(client, "dikw", Embedder()) == 0
    assert client.aliases["champion"] == "1"
    assert client.logged[0]["test_macro_f1"] == 1.0
    assert registry.promote(client, "dikw", Embedder()) == 1  # already champion

    client.aliases["challenger"] = "2"  # as good, not better
    assert registry.promote(client, "dikw", Embedder()) == 1
    assert client.aliases["champion"] == "1"

    assert registry.rollback(client, "dikw") == 1  # nothing to go back to
    client.aliases |= {"champion": "2", "previous": "1"}
    assert registry.rollback(client, "dikw") == 0
    assert (client.aliases["champion"], client.aliases["previous"]) == ("1", "2")


def test_a_bad_model_is_refused_and_a_better_one_keeps_previous(client):
    client.aliases = {"challenger": "9"}
    assert registry.promote(client, "dikw", Embedder()) == 1
    assert "champion" not in client.aliases
    client.aliases = {"challenger": "1", "champion": "9"}
    assert registry.promote(client, "dikw", Embedder()) == 0
    assert (client.aliases["champion"], client.aliases["previous"]) == ("1", "9")


def test_nothing_to_promote(client):
    assert registry.promote(client, "dikw", Embedder()) == 1
