import asyncio
import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from content_service.changes import Changes
from content_service.config import ContentSettings, get_settings
from content_service.core_client import CoreClient
from content_service.db import make_engine, make_sessionmaker
from content_service.routers import courses, exams, explain, jobs, lessons, ops, quizzes
from content_service.uploads import UploadGate
from prizma_common.apikeys import KeyStore
from prizma_common.auth import JWKSKeyProvider, JWTVerifier
from prizma_common.http import make_http_client
from prizma_common.logging import configure_logging
from prizma_common.metrics import instrument_app


def create_app(
    settings: ContentSettings | None = None, verifier: JWTVerifier | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.service_name, settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url, settings.db_pool_size)
        app.state.sessionmaker = make_sessionmaker(engine)
        async with make_http_client(settings.http_timeout_seconds) as client:
            if verifier is None:
                # Verify tokens locally with core's public keys (JWKS, cached 10 min).
                app.state.jwt_verifier = JWTVerifier(
                    JWKSKeyProvider(settings.jwks_url, client, settings.jwks_cache_ttl_seconds),
                    settings.jwt_issuer,
                    settings.jwt_audience,
                )
            app.state.core = CoreClient(client, settings.core_url)
            app.state.keys = KeyStore(
                client,
                settings.core_url,
                settings.content_core_api_key.get_secret_value(),
                settings.api_key_max_stale_seconds,
            )
            await app.state.keys.refresh()
            listen = asyncio.create_task(app.state.changes.listen())
            keep_fresh = asyncio.create_task(
                app.state.keys.keep_fresh(settings.api_key_refresh_seconds)
            )
            try:
                yield
            finally:
                for task in (keep_fresh, listen):
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                await engine.dispose()

    app = FastAPI(title="Prizma content-service", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.changes = Changes(settings.database_url)
    app.state.uploads = UploadGate()
    if verifier is not None:
        app.state.jwt_verifier = verifier
    instrument_app(app, settings.service_name)
    for router in (
        ops.router,
        courses.upload_router,
        courses.router,
        lessons.router,
        explain.router,
        quizzes.router,
        quizzes.internal_router,
        exams.router,
        jobs.router,
    ):
        app.include_router(router)
    return app
