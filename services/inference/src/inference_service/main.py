import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from inference_service.auth import KeyStore
from inference_service.config import InferenceSettings
from inference_service.monitoring import MonitoringState
from inference_service.onnx_models import Embedder, NliModel
from inference_service.prediction_log import PredictionLog
from inference_service.registry import ModelRegistry
from inference_service.routes import MODELS, admin_router, router
from prizma_common.http import make_http_client
from prizma_common.logging import configure_logging
from prizma_common.metrics import instrument_app

log = logging.getLogger(__name__)


async def _every(seconds: float, action: Callable[[], Awaitable[object]]) -> None:
    while True:
        await asyncio.sleep(seconds)
        try:
            await action()
        except Exception:
            log.exception("background refresh failed")


async def _refresh_keys(keys: KeyStore, seconds: float) -> None:
    """Every ``seconds``; every 5 s until the first load, so startup order does not matter."""
    while True:
        await asyncio.sleep(seconds if keys.usable else min(5.0, seconds))
        await keys.refresh()


async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without echoing the input: it can be NaN (not JSON) or course text."""
    errors = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


def create_app(settings: InferenceSettings | None = None) -> FastAPI:
    settings = settings or InferenceSettings()
    configure_logging(settings.service_name, settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = app.state
        state.prediction_log = PredictionLog(settings.data_dir / "predictions.db")
        async with make_http_client(settings.http_timeout_seconds) as client:
            state.keys = KeyStore(
                client,
                settings.core_url,
                settings.inference_core_api_key.get_secret_value(),
                settings.api_key_max_stale_seconds,
            )
            state.registry = ModelRegistry(
                client, settings.mlflow_url, settings.data_dir / "models"
            )
            for name in MODELS:
                state.registry.load_cached(name)
            await asyncio.gather(state.keys.refresh(), state.registry.refresh_all(MODELS))
            threads = settings.onnx_threads
            state.embedder = await asyncio.to_thread(
                Embedder, settings.pretrained_dir / "embedder", threads
            )
            state.nli = await asyncio.to_thread(NliModel, settings.pretrained_dir / "nli", threads)
            state.monitoring = MonitoringState(settings.data_dir / "monitoring.json")
            await asyncio.to_thread(state.prediction_log.prune, settings.prediction_log_days)
            tasks = [
                asyncio.create_task(
                    _every(
                        86400,
                        lambda: asyncio.to_thread(
                            state.prediction_log.prune, settings.prediction_log_days
                        ),
                    )
                ),
                asyncio.create_task(_refresh_keys(state.keys, settings.api_key_refresh_seconds)),
                asyncio.create_task(
                    _every(
                        settings.model_refresh_seconds, lambda: state.registry.refresh_all(MODELS)
                    )
                ),
            ]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                state.prediction_log.close()

    app = FastAPI(title="Prizma inference-service", version="0.2.0", lifespan=lifespan)
    for name in ("embedder", "nli", "prediction_log", "registry", "monitoring"):
        setattr(app.state, name, None)
    app.add_exception_handler(RequestValidationError, _validation_error)
    instrument_app(app, settings.service_name)
    app.include_router(router)
    app.include_router(admin_router)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
