"""core-service test fixtures: real Postgres, one rolled-back transaction per test.

Set TEST_DATABASE_URL (default: the `make test-db` container on 127.0.0.1:55432).
"""

import asyncio
import json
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

from core_service.clients import ServiceClients
from core_service.config import CoreSettings
from core_service.db import get_session
from core_service.main import create_app, set_clients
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


class FakeServices:
    """content-service (quizzes, erasure) and inference-service (mastery) as one MockTransport."""

    key = "pk_test_core"

    def __init__(self) -> None:
        self.quizzes: dict[str, dict] = {}
        self.erased: list[str] = []
        self.courses: dict[str, dict] = {}
        self.exams: dict[str, dict] = {}  # exam id -> what content-service was asked
        self.exam_status = "ready"
        self.groups: list[list[int]] | None = None  # None: everybody in one group
        self.content_down = False
        self.inference_down = False
        self.mastery: float | None = None  # fixed answer; None: the share correct on the concept
        self.features: list[list[float]] = []
        self.predictions = 0
        self.half_life: float | None = None  # days; None: no review model promoted
        self.records: list[dict[str, int]] = []
        self.grade = "partial"
        self.open_answers: list[dict] = []

    def add_quiz(
        self,
        owner: str,
        *,
        class_id: str | None = None,
        level: str = "information",
        course_id: str | None = None,
        concepts: dict[str, str] | None = None,
        per_concept: int = 3,
    ) -> dict:
        """The right answer to every question is choice 1."""
        concepts = concepts or {str(uuid.uuid4()): name for name in ("atp", "glucose")}
        quiz = {
            "id": str(uuid.uuid4()),
            "course_id": course_id or str(uuid.uuid4()),
            "owner_id": owner,
            "class_id": class_id,
            "level": level,
            "questions": [
                {
                    "id": str(uuid.uuid4()),
                    "concept_id": cid,
                    "concept": name,
                    "correct": 1,
                    "answer": name,
                    "explanation": f"because {name}",
                    "page": 3,
                }
                for cid, name in concepts.items()
                for _ in range(per_concept)
            ],
        }
        self.quizzes[quiz["id"]] = quiz
        return quiz

    def add_course(self, class_id: str | None, *concepts: str, status: str = "ready") -> str:
        course_id = str(uuid.uuid4())
        self.courses[course_id] = {
            "id": course_id,
            "title": "Photosynthesis",
            "status": status,
            "class_id": class_id,
            "concepts": [{"id": str(uuid.uuid4()), "name": c} for c in concepts],
        }
        return course_id

    def _write_exam(self, body: dict) -> httpx.Response:
        course = self.courses.get(body["course_id"])
        if course is None or course["class_id"] != body["class_id"]:
            return httpx.Response(404)
        if course["status"] != "ready":
            return httpx.Response(409)
        self.exams[body["exam_id"]] = {
            "questions": [
                {
                    "id": str(uuid.uuid4()),
                    "quiz_id": str(uuid.uuid5(uuid.NAMESPACE_OID, body["exam_id"] + level)),
                    "level": level,
                    "concept_id": c["id"],
                    "concept": c["name"],
                    "stem": f"{level} {c['name']} {n}?",
                    "options": ["a", "b", "c", "d"],
                    "correct": 1,
                    "explanation": f"because {c['name']}",
                    "page": 2,
                }
                for level in body["levels"]
                for c in course["concepts"]
                for n in range(2)
            ]
        }
        return httpx.Response(202, json={"queued": len(body["levels"])})

    def handler(self, request: httpx.Request) -> httpx.Response:
        content = request.url.host == "content"
        if self.content_down if content else self.inference_down:
            raise httpx.ConnectError("down")
        if request.headers.get("X-API-Key") != self.key:
            return httpx.Response(401)
        last = request.url.path.rsplit("/", 1)[-1]
        if request.method == "DELETE":
            self.erased.append(last)
            return httpx.Response(204)
        if content and "/internal/courses/" in request.url.path:
            course = self.courses.get(last)
            return httpx.Response(200, json=course) if course else httpx.Response(404)
        if content and request.method == "POST":
            return self._write_exam(json.loads(request.content))
        if content and "/internal/exams/" in request.url.path:
            exam = self.exams.get(last)
            if exam is None:
                return httpx.Response(404)
            return httpx.Response(200, json=exam | {"status": self.exam_status})
        if last == "groups":
            profiles = json.loads(request.content)["profiles"]
            groups = self.groups or [list(range(len(profiles)))]
            out = [
                {
                    "members": g,
                    "scores": [
                        sum(c) / len(g) for c in zip(*(profiles[i] for i in g), strict=False)
                    ],
                }
                for g in groups
            ]
            return httpx.Response(200, json={"groups": out, "bic": [0.0], "silhouette": None})
        if content:
            quiz = self.quizzes.get(last)
            return httpx.Response(200, json=quiz) if quiz else httpx.Response(404)
        items = json.loads(request.content)["items"]
        if last == "review":
            self.records = items
            if self.half_life is None:
                return httpx.Response(503)
            days = [{"id": "0" * 32, "half_life_days": self.half_life} for _ in items]
            return httpx.Response(200, json={"model_version": "1", "predictions": days})
        if last == "grade":
            self.open_answers += items
            return httpx.Response(200, json={"predictions": [{"grade": self.grade}]})
        self.features = items
        out = []
        for features in items:
            self.predictions += 1
            p = features[1] if self.mastery is None else self.mastery
            out.append({"id": f"{self.predictions:032x}", "p": p})
        return httpx.Response(200, json={"model_version": "4", "predictions": out})


@pytest.fixture
def services() -> FakeServices:
    return FakeServices()


@pytest.fixture
def app(
    settings: CoreSettings,
    sessionmaker: async_sessionmaker[AsyncSession],
    services: FakeServices,
) -> FastAPI:
    app = create_app(settings)
    client = httpx.AsyncClient(transport=httpx.MockTransport(services.handler))
    set_clients(app, ServiceClients(client, "http://content", "http://inference", services.key))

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

    async def user(self, role: str = "student") -> tuple[dict, dict[str, str]]:
        """A new account and its Authorization header."""
        user = await self.register(role)
        token = (await self.login(user["email"])).json()["access_token"]
        return user, bearer(token)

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
