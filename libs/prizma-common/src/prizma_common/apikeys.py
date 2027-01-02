"""X-API-Key check against an in-memory set of hashes, refreshed from core-service.

No service reads another's schema, so core-service exposes the active hashes on
``/api-keys/active``. User JWTs are never accepted here.
"""

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

import httpx
from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CallerKey:
    name: str
    scopes: frozenset[str]
    expires_at: datetime


class KeyStore:
    def __init__(
        self,
        client: httpx.AsyncClient,
        core_url: str,
        own_key: str,
        max_stale_seconds: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.url = f"{core_url.rstrip('/')}/api-keys/active"
        self.own_key = own_key
        self.max_stale_seconds = max_stale_seconds
        self.clock = clock
        self._keys: dict[str, CallerKey] = {}
        self._loaded_at: float | None = None
        self._loading: asyncio.Task[bool] | None = None

    @property
    def usable(self) -> bool:
        """False until the first load, and again once the last one is too old to trust."""
        return (
            self._loaded_at is not None and self.clock() - self._loaded_at <= self.max_stale_seconds
        )

    async def refresh(self) -> bool:
        """Replace the whole set. On any failure the previous set is kept (until it is stale)."""
        try:
            resp = await self.client.get(self.url, headers={"X-API-Key": self.own_key})
            resp.raise_for_status()
            keys = {
                k["key_hash"]: CallerKey(
                    k["name"], frozenset(k["scopes"]), datetime.fromisoformat(k["expires_at"])
                )
                for k in resp.json()
            }
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            log.warning("API key refresh failed", extra={"error": f"{type(exc).__name__}: {exc}"})
            return False
        self._keys = keys
        self._loaded_at = self.clock()
        return True

    async def ready(self) -> bool:
        """Whether keys can be checked. A call that comes before the first load does not wait for
        the next round of ``keep_fresh``: it loads them now, once for all the calls that wait."""
        if not self.usable:
            if self._loading is None or self._loading.done():
                self._loading = asyncio.create_task(self.refresh())
            await asyncio.shield(self._loading)
        return self.usable

    async def keep_fresh(self, seconds: float) -> None:
        """Every ``seconds``; every 5 s until the first load, so startup order does not matter."""
        while True:
            await asyncio.sleep(seconds if self.usable else min(5.0, seconds))
            await self.refresh()

    def find(self, raw: str) -> CallerKey | None:
        key = self._keys.get(hashlib.sha256(raw.encode()).hexdigest())
        if key is None or key.expires_at <= datetime.now(UTC):
            return None
        return key


_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(scope: str):
    async def dependency(
        request: Request, raw: Annotated[str | None, Security(_header)]
    ) -> CallerKey:
        if not raw:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
        store: KeyStore = request.app.state.keys
        if not await store.ready():
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "API keys not loaded yet",
                headers={"Retry-After": "5"},
            )
        key = store.find(raw)
        if key is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
        if scope not in key.scopes:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "API key lacks scope")
        return key

    return dependency
