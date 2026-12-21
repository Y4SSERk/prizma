"""content-service fixtures: real Postgres (content schema), RS256 tokens, generated PDFs."""

import asyncio
import os
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from content_service.migrate import upgrade

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://prizma:prizma@127.0.0.1:55432/prizma_test"
)


# --- database ----------------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def migrated_db() -> None:
    """Start from an empty `content` schema and run every migration once per session."""

    async def reset() -> None:
        engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("DROP SCHEMA IF EXISTS content CASCADE"))
        finally:
            await engine.dispose()

    try:
        asyncio.run(reset())
    except OSError as exc:
        pytest.exit(
            f"Test Postgres unreachable at {TEST_DATABASE_URL} ({exc}). Run `make test-db`."
        )
    upgrade(TEST_DATABASE_URL)


@pytest.fixture(scope="session")
def database_url() -> str:
    return TEST_DATABASE_URL


@pytest.fixture
async def sessionmaker() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    conn = await engine.connect()
    trans = await conn.begin()
    try:
        yield async_sessionmaker(
            bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
    finally:
        await trans.rollback()
        await conn.close()
        await engine.dispose()


@pytest.fixture
async def session(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with sessionmaker() as s:
        yield s
