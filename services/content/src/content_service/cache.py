"""Caches that make reruns free (spec section 9, "Cache + dedup").

- Format cache: one row per (section text hash, intelligence, DIKW level, prompt version).
- Response cache: raw LLM answers for the concept call, keyed by a hash of the whole prompt.

``DbCache`` (Postgres, used by the worker) and ``MemoryCache`` (tests; the golden runner saves it
as a JSON file) share one interface.
"""

import hashlib
import json
import uuid
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service.changes import announce
from content_service.models import AdaptedOutput, LLMCacheEntry

# Whose job is running: cached answers made from their PDF are erased with their account.
cache_owner: ContextVar[uuid.UUID | None] = ContextVar("cache_owner", default=None)


def sha256_hex(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\x1f")  # unit separator: ("ab", "c") never collides with ("a", "bc")
    return digest.hexdigest()


def format_key(text_hash: str, intelligence: str, level: str, prompt_version: str) -> str:
    return sha256_hex(text_hash, intelligence, level, prompt_version)


@dataclass(frozen=True, slots=True)
class FormatRow:
    cache_key: str
    text_hash: str
    intelligence: str
    dikw_level: str
    prompt_version: str
    content: dict[str, Any]
    model: str
    faithfulness: float | None = None
    flagged: bool = False
    draft: bool = False


@dataclass(frozen=True, slots=True)
class CachedResponse:
    endpoint: str
    model: str
    response: Any


class Cache(Protocol):
    async def get_formats(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Finished formats: a draft still has to be written."""
        ...

    async def get_drafts(self, keys: Sequence[str]) -> set[str]: ...

    async def put_formats(self, rows: Sequence[FormatRow]) -> None: ...

    async def get_response(self, key: str) -> CachedResponse | None: ...

    async def put_response(self, key: str, value: CachedResponse) -> None: ...


class DbCache:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self.sessionmaker = sessionmaker

    async def get_formats(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not keys:
            return {}
        async with self.sessionmaker() as session:
            rows = await session.execute(
                select(AdaptedOutput.cache_key, AdaptedOutput.content).where(
                    AdaptedOutput.cache_key.in_(list(keys)), ~AdaptedOutput.draft
                )
            )
            return {key: content for key, content in rows}

    async def get_drafts(self, keys: Sequence[str]) -> set[str]:
        async with self.sessionmaker() as session:
            return set(
                await session.scalars(
                    select(AdaptedOutput.cache_key).where(
                        AdaptedOutput.cache_key.in_(list(keys)), AdaptedOutput.draft
                    )
                )
            )

    async def put_formats(self, rows: Sequence[FormatRow]) -> None:
        if not rows:
            return
        async with self.sessionmaker() as session:
            # Two jobs may race on the same text: first writer wins, both results are valid. Only a
            # draft gives way, to a finished format.
            new = insert(AdaptedOutput).values([asdict(r) for r in rows])
            await session.execute(
                new.on_conflict_do_update(
                    index_elements=["cache_key"],
                    set_={
                        name: new.excluded[name]
                        for name in ("content", "model", "faithfulness", "flagged", "draft")
                    },
                    where=AdaptedOutput.draft & ~new.excluded.draft,
                )
            )
            await announce(session)
            await session.commit()

    async def get_response(self, key: str) -> CachedResponse | None:
        async with self.sessionmaker() as session:
            row = await session.get(LLMCacheEntry, key)
            return CachedResponse(row.endpoint, row.model, row.response) if row else None

    async def put_response(self, key: str, value: CachedResponse) -> None:
        async with self.sessionmaker() as session:
            await session.execute(
                insert(LLMCacheEntry)
                .values(
                    key=key,
                    endpoint=value.endpoint,
                    model=value.model,
                    response=value.response,
                    owner_id=cache_owner.get(),
                )
                .on_conflict_do_nothing(index_elements=["key"])
            )
            await session.commit()


class MemoryCache:
    def __init__(self) -> None:
        self.formats: dict[str, dict[str, Any]] = {}
        self.drafts: dict[str, dict[str, Any]] = {}
        self.responses: dict[str, CachedResponse] = {}

    async def get_formats(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        return {k: self.formats[k] for k in keys if k in self.formats}

    async def put_formats(self, rows: Sequence[FormatRow]) -> None:
        for row in rows:
            (self.drafts if row.draft else self.formats).setdefault(row.cache_key, row.content)

    async def get_drafts(self, keys: Sequence[str]) -> set[str]:
        return {k for k in keys if k in self.drafts}

    async def get_response(self, key: str) -> CachedResponse | None:
        return self.responses.get(key)

    async def put_response(self, key: str, value: CachedResponse) -> None:
        self.responses.setdefault(key, value)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "formats": self.formats,
            "responses": {k: asdict(v) for k, v in self.responses.items()},
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MemoryCache":
        cache = cls()
        if path.exists():
            data = json.loads(path.read_bytes())
            cache.formats = data.get("formats", {})
            cache.responses = {k: CachedResponse(**v) for k, v in data.get("responses", {}).items()}
        return cache
