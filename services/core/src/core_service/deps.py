"""core-service dependencies: current user from the DB, API-key authentication."""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select

from core_service.clients import ServiceClients
from core_service.config import CoreSettings
from core_service.db import SessionDep
from core_service.models import ApiKey, User
from core_service.security import TokenIssuer, sha256_hex
from prizma_common.auth import CurrentPrincipal


def get_settings_dep(request: Request) -> CoreSettings:
    return request.app.state.settings


def get_issuer(request: Request) -> TokenIssuer:
    return request.app.state.token_issuer


def get_clients(request: Request) -> ServiceClients:
    return request.app.state.clients


def get_graph(request: Request) -> Any:
    return request.app.state.assessment


ClientsDep = Annotated[ServiceClients, Depends(get_clients)]
GraphDep = Annotated[Any, Depends(get_graph)]
SettingsDep = Annotated[CoreSettings, Depends(get_settings_dep)]
IssuerDep = Annotated[TokenIssuer, Depends(get_issuer)]


async def get_current_user(principal: CurrentPrincipal, session: SessionDep) -> User:
    """The token is valid; the user must also still exist and be active."""
    try:
        user_id = uuid.UUID(principal.sub)
    except ValueError:
        user_id = None
    user = await session.get(User, user_id) if user_id else None
    if user is None or not user.is_active:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(*scopes: str):
    """Authenticate a machine caller by ``X-API-Key`` and check it holds every given scope."""
    needed = frozenset(scopes)

    async def dependency(
        session: SessionDep, raw: Annotated[str | None, Security(_api_key_header)]
    ) -> ApiKey:
        invalid = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
        if not raw:
            raise invalid
        key = await session.scalar(select(ApiKey).where(ApiKey.key_hash == sha256_hex(raw)))
        now = datetime.now(UTC)
        if key is None or key.revoked_at is not None or key.expires_at <= now:
            raise invalid
        if not needed <= set(key.scopes):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "API key lacks scope")
        return key

    return dependency
