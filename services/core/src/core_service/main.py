from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from core_service.config import CoreSettings, get_settings
from core_service.db import make_engine, make_sessionmaker
from core_service.routers import admin, api_keys, auth, ops, users
from core_service.security import SigningKeys, TokenIssuer
from prizma_common.auth import JWTVerifier, StaticKeyProvider
from prizma_common.logging import configure_logging
from prizma_common.metrics import instrument_app


def init_auth_state(app: FastAPI, settings: CoreSettings) -> None:
    """Load the RSA key pair; core verifies its own tokens with its public key (no HTTP hop)."""
    keys = SigningKeys.load(settings.jwt_private_key_path, settings.jwt_public_key_path)
    app.state.settings = settings
    app.state.token_issuer = TokenIssuer(
        keys, settings.jwt_issuer, settings.jwt_audience, settings.access_token_ttl_seconds
    )
    app.state.jwt_verifier = JWTVerifier(
        StaticKeyProvider({keys.kid: keys.public_key}), settings.jwt_issuer, settings.jwt_audience
    )


def create_app(settings: CoreSettings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.service_name, settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url, settings.db_pool_size)
        app.state.sessionmaker = make_sessionmaker(engine)
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(
        title="Prizma core-service",
        version="0.1.0",
        lifespan=lifespan,
    )
    init_auth_state(app, settings)
    instrument_app(app, settings.service_name)
    for router in (ops.router, auth.router, users.router, admin.router, api_keys.router):
        app.include_router(router)
    return app
