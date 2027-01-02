from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from content_service.config import ContentSettings, get_settings
from content_service.db import make_engine, make_sessionmaker
from content_service.routers import courses, jobs, lessons, ops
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
            try:
                yield
            finally:
                await engine.dispose()

    app = FastAPI(title="Prizma content-service", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    if verifier is not None:
        app.state.jwt_verifier = verifier
    instrument_app(app, settings.service_name)
    for router in (ops.router, courses.router, lessons.router, jobs.router):
        app.include_router(router)
    return app
