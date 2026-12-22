import asyncio
import hashlib
import time
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, status
from prometheus_client import Histogram

from inference_service.auth import require_key
from inference_service.onnx_models import NLI_LABELS, Embedder, NliModel
from inference_service.prediction_log import PredictionLog, PredictionRow
from inference_service.registry import ModelRegistry
from inference_service.schemas import (
    DikwIn,
    DikwOut,
    DikwPrediction,
    EmbedIn,
    EmbedOut,
    NliIn,
    NliOut,
    NliPrediction,
    ReloadOut,
)

DIKW = "dikw"

MODEL_LATENCY = Histogram(
    "prizma_model_latency_seconds",
    "Model time per batch (tokenise + run)",
    ["model", "version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

router = APIRouter(tags=["predict"], dependencies=[Depends(require_key("predict:read"))])
admin_router = APIRouter(
    prefix="/admin", tags=["admin"], dependencies=[Depends(require_key("models:admin"))]
)


def _state(name: str, what: str):
    def get(request: Request):
        value = getattr(request.app.state, name)
        if value is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"{what} not loaded")
        return value

    return get


EmbedderDep = Annotated[Embedder, Depends(_state("embedder", "embedding model"))]
NliDep = Annotated[NliModel, Depends(_state("nli", "NLI model"))]
LogDep = Annotated[PredictionLog, Depends(_state("prediction_log", "prediction log"))]
RegistryDep = Annotated[ModelRegistry, Depends(_state("registry", "model registry"))]


async def _timed(model: str, version: str, fn, *args) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    out = await asyncio.to_thread(fn, *args)
    seconds = time.perf_counter() - start
    MODEL_LATENCY.labels(model, version).observe(seconds)
    return out, seconds * 1000


def _hash(*parts: bytes) -> str:
    return hashlib.sha256(b"\x1f".join(parts)).hexdigest()


@router.post("/embed", response_model=EmbedOut)
async def embed(body: EmbedIn, embedder: EmbedderDep) -> EmbedOut:
    vectors, _ = await _timed("embedder", embedder.version, embedder.embed, body.texts)
    return EmbedOut(model_version=embedder.version, vectors=np.round(vectors, 6).tolist())


@router.post("/predict/dikw", response_model=DikwOut)
async def predict_dikw(
    body: DikwIn, request: Request, registry: RegistryDep, log: LogDep
) -> DikwOut:
    model = registry.models.get(DIKW)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no DIKW model promoted yet")
    if body.embeddings is not None:
        vectors, embed_ms = np.asarray(body.embeddings, dtype=np.float32), 0.0
    else:
        embedder = _state("embedder", "embedding model")(request)
        vectors, embed_ms = await _timed("embedder", embedder.version, embedder.embed, body.texts)
    probs, model_ms = await _timed(DIKW, model.version, model.predict, vectors)
    results = [
        (model.classes[int(p.argmax())], dict(zip(model.classes, _round(p), strict=True)))
        for p in probs
    ]
    rows = [
        PredictionRow(
            input_hash=_hash(v.tobytes()),
            features={"embedding": [round(float(x), 4) for x in v]},  # for drift checks (week 7)
            prediction={"level": level, "probabilities": p},
        )
        for v, (level, p) in zip(vectors, results, strict=True)
    ]
    ids = await asyncio.to_thread(log.write, DIKW, model.version, rows, embed_ms + model_ms)
    return DikwOut(
        model_version=model.version,
        predictions=[
            DikwPrediction(id=i, level=level, probabilities=p)
            for i, (level, p) in zip(ids, results, strict=True)
        ],
    )


@router.post("/predict/nli", response_model=NliOut)
async def predict_nli(body: NliIn, nli: NliDep, log: LogDep) -> NliOut:
    pairs = [(p.premise, p.hypothesis) for p in body.pairs]
    probs, ms = await _timed("nli", nli.version, nli.predict, pairs)
    results = [
        (NLI_LABELS[int(p.argmax())], dict(zip(NLI_LABELS, _round(p), strict=True))) for p in probs
    ]
    rows = [
        PredictionRow(
            input_hash=_hash(a.encode(), b.encode()),
            features={"premise_chars": len(a), "hypothesis_chars": len(b)},
            prediction={"label": label, "probabilities": p},
        )
        for (a, b), (label, p) in zip(pairs, results, strict=True)
    ]
    ids = await asyncio.to_thread(log.write, "nli", nli.version, rows, ms)
    return NliOut(
        model_version=nli.version,
        predictions=[
            NliPrediction(id=i, label=label, probabilities=p)
            for i, (label, p) in zip(ids, results, strict=True)
        ],
    )


def _round(probs: np.ndarray) -> list[float]:
    return [round(float(x), 4) for x in probs]


@admin_router.post("/reload", response_model=ReloadOut)
async def reload_models(registry: RegistryDep) -> ReloadOut:
    """Pick up a promotion or rollback now instead of at the next poll."""
    reloaded = await registry.refresh(DIKW)
    return ReloadOut(reloaded=reloaded, versions={n: m.version for n, m in registry.models.items()})
