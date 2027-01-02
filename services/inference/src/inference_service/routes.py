import asyncio
import hashlib
import time
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from prometheus_client import Histogram

from inference_service.groups import group_profiles
from inference_service.monitoring import MonitoringState
from inference_service.onnx_models import NLI_LABELS, Embedder, NliModel
from inference_service.prediction_log import PredictionLog, PredictionRow
from inference_service.registry import ModelRegistry
from inference_service.schemas import (
    DikwIn,
    DikwOut,
    DikwPrediction,
    EmbedIn,
    EmbedOut,
    GradeIn,
    GradeOut,
    GradePrediction,
    GroupsIn,
    GroupsOut,
    LabelsIn,
    LabelsOut,
    LoggedPrediction,
    MasteryIn,
    MasteryOut,
    MasteryPrediction,
    ModelName,
    MonitoringIn,
    NliIn,
    NliOut,
    NliPrediction,
    ProfileGroup,
    ReloadOut,
    ReviewIn,
    ReviewPrediction,
    ReviewTimesOut,
)
from prizma_common import grading, reviews
from prizma_common.apikeys import CallerKey, require_key
from prizma_common.kt import FEATURES

DIKW, KT, GRADE, REVIEW = "dikw", "kt", "grade", "review"
MODELS = (DIKW, KT, GRADE, REVIEW)

MODEL_LATENCY = Histogram(
    "prizma_model_latency_seconds",
    "Model time per batch (tokenise + run)",
    ["model", "version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

Reader = Annotated[CallerKey, Depends(require_key("predict:read"))]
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
MonitoringDep = Annotated[MonitoringState, Depends(_state("monitoring", "monitoring"))]


def is_simulated(
    key: Reader, x_simulation: Annotated[bool, Header(description="make simulate-drift")] = False
) -> bool:
    """Simulated rows are hidden from monitoring, so only the admin key may write them."""
    if x_simulation and "models:admin" not in key.scopes:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "API key lacks scope")
    return x_simulation


Simulated = Annotated[bool, Depends(is_simulated)]


async def _timed(model: str, version: str, fn, *args) -> tuple[Any, float]:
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
    body: DikwIn, request: Request, registry: RegistryDep, log: LogDep, simulated: Simulated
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
    ids = await asyncio.to_thread(
        log.write, DIKW, model.version, rows, embed_ms + model_ms, simulated
    )
    return DikwOut(
        model_version=model.version,
        predictions=[
            DikwPrediction(id=i, level=level, probabilities=p)
            for i, (level, p) in zip(ids, results, strict=True)
        ],
    )


@router.post("/predict/mastery", response_model=MasteryOut)
async def predict_mastery(
    body: MasteryIn, registry: RegistryDep, log: LogDep, simulated: Simulated
) -> MasteryOut:
    """Probability that the learner answers the next question on each concept correctly."""
    model = registry.models.get(KT)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no mastery model promoted yet")
    x = np.asarray(body.items, dtype=np.float32)
    probs, ms = await _timed(KT, model.version, model.predict, x)
    results = [round(float(p), 4) for p in probs[:, 1]]
    rows = [
        PredictionRow(
            input_hash=_hash(v.tobytes()),
            features=dict(zip(FEATURES, (round(float(f), 5) for f in v), strict=True)),
            prediction={"p": p},
        )
        for v, p in zip(x, results, strict=True)
    ]
    ids = await asyncio.to_thread(log.write, KT, model.version, rows, ms, simulated)
    return MasteryOut(
        model_version=model.version,
        predictions=[MasteryPrediction(id=i, p=p) for i, p in zip(ids, results, strict=True)],
    )


@router.post("/predict/grade", response_model=GradeOut)
async def predict_grade(
    body: GradeIn, registry: RegistryDep, embedder: EmbedderDep, log: LogDep, simulated: Simulated
) -> GradeOut:
    """Wrong, partly right or right, by comparison with reference answers. An estimate for
    practice: it agrees with human raters far less than they agree with each other."""
    model = registry.models.get(GRADE)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no grading model promoted yet")
    # Several answers to one question share its references: each text is embedded once.
    texts = list(dict.fromkeys(t for i in body.items for t in (i.answer, *i.references)))
    vectors, embed_ms = await _timed("embedder", embedder.version, embedder.embed, texts)
    row = {text: n for n, text in enumerate(texts)}
    x = np.array(
        [
            grading.features(
                i.answer,
                i.references,
                [float(vectors[row[i.answer]] @ vectors[row[r]]) for r in i.references],
            )
            for i in body.items
        ],
        dtype=np.float32,
    )
    probs, model_ms = await _timed(GRADE, model.version, model.predict, x)
    results = []
    for item, p in zip(body.items, probs, strict=True):
        grade = "wrong" if grading.is_empty(item.answer) else model.classes[int(p.argmax())]
        results.append((grade, dict(zip(model.classes, _round(p), strict=True))))
    rows = [
        PredictionRow(  # the answer itself is never stored
            input_hash=_hash(v.tobytes()),
            features=dict(zip(grading.FEATURES, (round(float(f), 5) for f in v), strict=True)),
            prediction={"grade": grade, "probabilities": p},
        )
        for v, (grade, p) in zip(x, results, strict=True)
    ]
    ids = await asyncio.to_thread(
        log.write, GRADE, model.version, rows, embed_ms + model_ms, simulated
    )
    return GradeOut(
        model_version=model.version,
        predictions=[
            GradePrediction(id=i, grade=grade, probabilities=p)
            for i, (grade, p) in zip(ids, results, strict=True)
        ],
    )


@router.post("/predict/review", response_model=ReviewTimesOut)
async def predict_review(
    body: ReviewIn, registry: RegistryDep, log: LogDep, simulated: Simulated
) -> ReviewTimesOut:
    """How long a learner will remember each concept: its half-life in days."""
    model = registry.models.get(REVIEW)
    if model is None:  # not a failure: core-service then uses fixed intervals, at every quiz
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no review model promoted yet")
    x = np.array([reviews.features(i.right, i.wrong) for i in body.items], dtype=np.float32)
    days, ms = await _timed(REVIEW, model.version, model.predict, x)
    results = [round(float(d), 4) for d in days[:, 0]]
    rows = [
        PredictionRow(
            input_hash=_hash(v.tobytes()),
            features=dict(zip(reviews.FEATURES, (round(float(f), 5) for f in v), strict=True)),
            prediction={"half_life_days": d},
        )
        for v, d in zip(x, results, strict=True)
    ]
    ids = await asyncio.to_thread(log.write, REVIEW, model.version, rows, ms, simulated)
    return ReviewTimesOut(
        model_version=model.version,
        predictions=[
            ReviewPrediction(id=i, half_life_days=d) for i, d in zip(ids, results, strict=True)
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


@router.post("/predict/groups", response_model=GroupsOut)
async def predict_groups(body: GroupsIn) -> GroupsOut:
    """Split a class into 1 to 3 groups of similar profiles. Not logged: profiles are personal."""
    profiles = np.asarray(body.profiles)
    found, _ = await _timed("groups", "gmm", group_profiles, profiles)
    groups = []
    for n in range(found.k):
        members = np.flatnonzero(found.labels == n)
        groups.append(
            ProfileGroup(members=members.tolist(), scores=_round(profiles[members].mean(axis=0)))
        )
    return GroupsOut(groups=groups, bic=found.bic, silhouette=found.silhouette)


def _round(probs: np.ndarray) -> list[float]:
    return [round(float(x), 4) for x in probs]


@admin_router.post("/reload", response_model=ReloadOut)
async def reload_models(registry: RegistryDep) -> ReloadOut:
    """Pick up a promotion or rollback now instead of at the next poll."""
    reloaded = await registry.refresh_all(MODELS)
    return ReloadOut(reloaded=reloaded, versions={n: m.version for n, m in registry.models.items()})


@admin_router.get("/predictions", response_model=list[LoggedPrediction])
async def logged_predictions(
    model: ModelName,
    log: LogDep,
    since: Annotated[float, Query(ge=0, description="Unix time")] = 0.0,
    simulated: bool = False,
    limit: Annotated[int, Query(ge=1, le=20000)] = 5000,
) -> list[dict[str, Any]]:
    """The prediction log, for drift checks: only this service opens the SQLite file."""
    return await asyncio.to_thread(log.read, model, since, simulated, limit)


@admin_router.post("/labels", response_model=LabelsOut)
async def join_labels(body: LabelsIn, log: LogDep) -> LabelsOut:
    """Delayed labels: what really happened, joined onto the prediction by id."""
    pairs = [(x.id, x.label) for x in body.labels]
    return LabelsOut(updated=await asyncio.to_thread(log.set_labels, pairs))


@admin_router.post("/monitoring", status_code=status.HTTP_204_NO_CONTENT)
async def publish_monitoring(body: MonitoringIn, monitoring: MonitoringDep) -> None:
    await asyncio.to_thread(monitoring.update, body)
