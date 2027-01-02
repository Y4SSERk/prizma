"""Uploads are checked before they are received.

FastAPI reads the whole form first and only then asks who is calling, so anyone could fill the
container's memory with 50 MB files. Here the caller is known, the size is announced, and only so
many bytes are taken in at a time.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import HTTPException, Request, Response, status
from fastapi.routing import APIRoute

from prizma_common.auth import authenticate

UPLOADERS = ("teacher", "student")

FORM_OVERHEAD = 64 * 1024  # the other fields, and what multipart adds
AT_ONCE = 64 * 1024 * 1024  # bytes; the container has 384 MB, and /tmp is in memory
PATIENCE = 60.0  # seconds to wait for other uploads to finish


class Busy(Exception):
    pass


class UploadGate:
    """First come, first served, as long as the files being received fit together; one per user."""

    def __init__(self, at_once: int = AT_ONCE, patience: float = PATIENCE) -> None:
        self.at_once = at_once
        self.patience = patience
        self.taken = 0
        self._users: set[uuid.UUID] = set()
        self._turn = asyncio.Lock()
        self._freed = asyncio.Event()

    async def _take(self, size: int) -> None:
        async with self._turn:
            while self.taken and self.taken + size > self.at_once:
                self._freed.clear()
                await self._freed.wait()
            self.taken += size

    @asynccontextmanager
    async def room(self, user_id: uuid.UUID, size: int) -> AsyncIterator[None]:
        if user_id in self._users:
            raise Busy
        self._users.add(user_id)
        try:
            try:
                async with asyncio.timeout(self.patience):
                    await self._take(size)
            except TimeoutError:
                raise Busy from None
            try:
                yield
            finally:
                self.taken -= size
                self._freed.set()
        finally:
            self._users.discard(user_id)


def _announced_size(request: Request, limit: int) -> int:
    try:
        size = int(request.headers["content-length"])
        if size < 0:
            raise ValueError
    except (KeyError, ValueError):
        raise HTTPException(status.HTTP_411_LENGTH_REQUIRED, "Send the size of the file") from None
    if size > limit + FORM_OVERHEAD:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"PDF larger than {limit // (1024 * 1024)} MB"
        )
    return size


class UploadRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handle: Any = super().get_route_handler()

        async def checked(request: Request) -> Response:
            principal = await authenticate(request)
            if principal.role not in UPLOADERS:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role")
            size = _announced_size(request, request.app.state.settings.max_upload_bytes)
            try:
                async with request.app.state.uploads.room(uuid.UUID(principal.sub), size):
                    return await handle(request)
            except Busy:
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE,
                    "Other files are being received, try again in a minute",
                    headers={"Retry-After": "30"},
                ) from None

        return checked
