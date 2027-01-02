"""core-service test fixtures: real Postgres, one rolled-back transaction per test.

Set TEST_DATABASE_URL (default: the `make test-db` container on 127.0.0.1:55432).
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from core_service.config import CoreSettings
from core_service.db import get_session
from core_service.main import create_app
from core_service.migrate import upgrade
from core_service.models import Role, User
from core_service.security import hash_password

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://prizma:prizma@127.0.0.1:55432/prizma_test"
)
PASSWORD = "correct-horse-battery"
COOKIE = "prizma_refresh"


def _write_keys(directory: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = directory / "jwt_private.pem"
    public = directory / "jwt_public.pem"
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return private, public


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> CoreSettings:
    private, public = _write_keys(tmp_path_factory.mktemp("keys"))
    return CoreSettings(
        _env_file=None,
        env="test",
        database_url=TEST_DATABASE_URL,
        jwt_private_key_path=private,
        jwt_public_key_path=public,
        refresh_cookie_path="/auth",
        api_key_env="test",
    )


@pytest.fixture(scope="session", autouse=True)
def migrated_db() -> None:
    """Start from an empty `core` schema and run every migration once per test session."""

    async def reset() -> None:
        engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("DROP SCHEMA IF EXISTS core CASCADE"))
        finally:
            await engine.dispose()

    try:
        asyncio.run(reset())
    except OSError as exc:
        pytest.exit(
            f"Test Postgres unreachable at {TEST_DATABASE_URL} ({exc}). Run `make test-db`.",
            returncode=3,
        )
    upgrade(TEST_DATABASE_URL)


@pytest.fixture
async def sessionmaker() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    conn = await engine.connect()
    trans = await conn.begin()
    try:
        # Route commits to savepoints so the outer transaction can be rolled back.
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


@pytest.fixture
def app(settings: CoreSettings, sessionmaker: async_sessionmaker[AsyncSession]) -> FastAPI:
    app = create_app(settings)

    async def override() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as s:
            yield s

    app.dependency_overrides[get_session] = override
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # https so the Secure refresh cookie is stored and sent back by httpx.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    ) as c:
        yield c


# --- helpers (exposed as the `api` fixture: importlib mode cannot import conftest) -----------


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class Api:
    password = PASSWORD
    cookie = COOKIE

    def __init__(self, client: httpx.AsyncClient, app: FastAPI) -> None:
        self.client = client
        self.app = app

    bearer = staticmethod(bearer)

    async def register(self, role: str = "student", email: str | None = None) -> dict:
        email = email or f"{uuid.uuid4().hex[:10]}@example.com"
        resp = await self.client.post(
            "/auth/register", json={"email": email, "password": PASSWORD, "role": role}
        )
        assert resp.status_code == 201, resp.text
        return resp.json()

    async def login(self, email: str, password: str = PASSWORD) -> httpx.Response:
        return await self.client.post("/auth/login", json={"email": email, "password": password})

    async def refresh_with(self, raw: str | None) -> httpx.Response:
        """Send exactly this refresh cookie (or none), ignoring the client's cookie jar."""
        self.client.cookies.clear()
        headers = {"Cookie": f"{COOKIE}={raw}"} if raw else {}
        return await self.client.post("/auth/refresh", headers=headers)

    async def logout_with(self, raw: str | None) -> httpx.Response:
        self.client.cookies.clear()
        headers = {"Cookie": f"{COOKIE}={raw}"} if raw else {}
        return await self.client.post("/auth/logout", headers=headers)


@pytest.fixture
def api(client: httpx.AsyncClient, app: FastAPI) -> Api:
    return Api(client, app)


@pytest.fixture
async def student(api: Api) -> tuple[dict, str]:
    """A registered, logged-in student: (user json, access token)."""
    user = await api.register("student")
    resp = await api.login(user["email"])
    return user, resp.json()["access_token"]


@pytest.fixture
async def admin(api: Api, session: AsyncSession) -> tuple[User, str]:
    """An admin (created directly in the DB, like the CLI does) and its access token."""
    user = User(
        email=f"admin-{uuid.uuid4().hex[:8]}@example.com",
        password_hash=hash_password(PASSWORD),
        role=Role.ADMIN,
    )
    session.add(user)
    await session.commit()
    resp = await api.login(user.email)
    assert resp.status_code == 200, resp.text
    return user, resp.json()["access_token"]
