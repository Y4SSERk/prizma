"""Fixtures: a real (tiny) ONNX tagger, fake pretrained models, an in-memory core-service."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from skl2onnx import to_onnx
from sklearn.linear_model import LogisticRegression

from inference_service.auth import KeyStore
from inference_service.config import InferenceSettings
from inference_service.main import create_app
from inference_service.monitoring import MonitoringState
from inference_service.onnx_models import EMBEDDER_VERSION, EMBEDDING_DIM
from inference_service.prediction_log import PredictionLog
from inference_service.registry import ModelRegistry
from prizma_common.kt import FEATURES

LEVELS = ["data", "information", "knowledge", "wisdom"]


def vector(axis: int) -> list[float]:
    return np.eye(EMBEDDING_DIM, dtype=np.float32)[axis].tolist()


def write_bundle(directory: Path, shift: int = 0, **meta) -> Path:
    """A tagger that maps unit axis i to level (i + shift) % 4."""
    x = np.eye(EMBEDDING_DIM, dtype=np.float32)[:4]
    y = np.array([LEVELS[(i + shift) % 4] for i in range(4)])
    model = LogisticRegression(C=100).fit(np.repeat(x, 5, axis=0), np.repeat(y, 5))
    onx = to_onnx(
        model,
        x[:1],
        initial_types=None,
        options={id(model): {"zipmap": False}},
    ).SerializeToString()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.onnx").write_bytes(onx)
    info = {
        "classes": list(model.classes_),
        "embedder": EMBEDDER_VERSION,
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
    } | meta
    (directory / "meta.json").write_text(json.dumps(info), encoding="utf-8")
    return directory


def write_kt_bundle(directory: Path, **meta) -> Path:
    """Mastery grows with the share correct on the concept."""
    x = np.zeros((40, len(FEATURES)), dtype=np.float32)
    x[20:, FEATURES.index("skill_rate")] = 1
    model = LogisticRegression(C=100).fit(x, np.repeat([0, 1], 20))
    onx = to_onnx(model, x[:1], options={id(model): {"zipmap": False}}).SerializeToString()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.onnx").write_bytes(onx)
    info = {
        "classes": ["incorrect", "correct"],
        "features": list(FEATURES),
        "onnx_sha256": hashlib.sha256(onx).hexdigest(),
    } | meta
    (directory / "meta.json").write_text(json.dumps(info), encoding="utf-8")
    return directory


class FakeEmbedder:
    version = EMBEDDER_VERSION

    def embed(self, texts):
        return np.array([vector(len(t) % 4) for t in texts], dtype=np.float32)


class FakeNli:
    version = "fake-nli"

    def predict(self, pairs):
        return np.array([[0.1, 0.8, 0.1] if h in p else [0.7, 0.1, 0.2] for p, h in pairs])


class FakeCore:
    """core-service's /api-keys/active behind an httpx MockTransport."""

    own_key = "pk_test_inference"

    def __init__(self) -> None:
        self.keys: dict[str, dict] = {}
        self.down = False
        self.calls = 0

    def add(self, raw: str, *scopes: str, expires_in: float = 3600) -> str:
        self.keys[raw] = {
            "name": raw,
            "key_hash": hashlib.sha256(raw.encode()).hexdigest(),
            "scopes": list(scopes),
            "expires_at": (datetime.now(UTC) + timedelta(seconds=expires_in)).isoformat(),
        }
        return raw

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.down:
            raise httpx.ConnectError("core is down")
        if request.headers.get("X-API-Key") != self.own_key:
            return httpx.Response(401)
        return httpx.Response(200, json=list(self.keys.values()))

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def bundle():
    return write_bundle


@pytest.fixture
def kt_bundle():
    return write_kt_bundle


@pytest.fixture
def axis():
    return vector


@pytest.fixture
def core() -> FakeCore:
    return FakeCore()


@pytest.fixture
async def app(core, tmp_path):
    """The app with its state filled in by hand (ASGITransport does not run the lifespan)."""
    app = create_app(InferenceSettings(_env_file=None, env="test", data_dir=tmp_path))
    core.add("reader", "predict:read")
    core.add("admin", "models:admin")
    core.add("operator", "models:admin", "predict:read")
    app.state.keys = KeyStore(core.client(), "http://core", core.own_key)
    await app.state.keys.refresh()
    app.state.embedder = FakeEmbedder()
    app.state.nli = FakeNli()
    app.state.prediction_log = PredictionLog(tmp_path / "predictions.db")
    app.state.registry = ModelRegistry(core.client(), "", tmp_path / "models")
    write_bundle(tmp_path / "models" / "dikw" / "3")
    (tmp_path / "models" / "dikw" / "current").write_text("3")
    assert app.state.registry.load_cached("dikw")
    write_kt_bundle(tmp_path / "models" / "kt" / "7")
    (tmp_path / "models" / "kt" / "current").write_text("7")
    assert app.state.registry.load_cached("kt")
    app.state.monitoring = MonitoringState(tmp_path / "monitoring.json")
    yield app
    app.state.prediction_log.close()


@pytest.fixture
async def client(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c
