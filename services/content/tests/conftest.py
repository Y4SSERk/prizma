"""content-service fixtures: real Postgres (content schema), RS256 tokens, generated PDFs."""

import asyncio
import hashlib
import io
import json
import os
import re
import textwrap
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import jwt
import pypdfium2 as pdfium
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from content_service.config import ContentSettings
from content_service.core_client import CoreClient
from content_service.db import get_session
from content_service.main import create_app
from content_service.migrate import upgrade
from content_service.pipeline.llm import LLMClient, LLMEndpoint
from prizma_common.apikeys import KeyStore
from prizma_common.auth import JWTVerifier, StaticKeyProvider, jwk_thumbprint

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://prizma:prizma@127.0.0.1:55432/prizma_test"
)


# --- PDF generation (no fixture files: a minimal valid PDF writer) ----------------------------


def make_pdf(pages: list[list[str]]) -> bytes:
    """Build a text PDF; each page is a list of lines (Helvetica 11pt, wrapped at 90 chars)."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    pages_id = len(objects) + 1 + 2 * len(pages)  # reserve: page+content per page, then Pages
    kids = []
    for lines in pages:
        wrapped: list[str] = []
        for line in lines:
            wrapped.extend(textwrap.wrap(line, 90) or [""])
        ops = ["BT", "/F1 11 Tf", "13 TL", "50 790 Td"]
        for line in wrapped:
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({safe}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("cp1252", "replace")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        kids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 595 842] "
                b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
                % (pages_id, font, content)
            )
        )
    assert (
        add(
            b"<< /Type /Pages /Kids [%s] /Count %d >>"
            % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))
        )
        == pages_id
    )
    catalog = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        xref,
    )
    return bytes(out)


def make_scan(pdf: bytes, pages: set[int] | None = None) -> bytes:
    """The same PDF with its pages (or those listed, from 0) turned into pictures."""
    source, out = pdfium.PdfDocument(pdf), pdfium.PdfDocument.new()
    for index in range(len(source)):
        if pages is not None and index not in pages:
            out.import_pages(source, [index])
            continue
        width, height = source[index].get_size()
        image = pdfium.PdfImage.new(out)
        image.set_bitmap(source[index].render(scale=200 / 72))
        image.set_matrix(pdfium.PdfMatrix().scale(width, height))
        page = out.new_page(width, height)
        page.insert_obj(image)
        page.gen_content()
    buffer = io.BytesIO()
    out.save(buffer)
    return buffer.getvalue()


SAMPLE_COURSE = [
    [
        "Biology 101",
        "",
        "1 Photosynthesis",
        "",
        "Photosynthesis is the process by which green plants convert light energy into chemical "
        "energy stored in glucose. Photosynthesis takes place in the chloroplast, an organelle "
        "found in plant cells. The chloroplast contains chlorophyll, a green pigment that absorbs "
        "light energy.",
        "",
        "Chlorophyll is a pigment that absorbs mostly blue and red light and reflects green light. "
        "Because chlorophyll reflects green light, leaves look green. Without chlorophyll, the "
        "chloroplast could not capture light energy for photosynthesis.",
        "",
        "1",
    ],
    [
        "Biology 101",
        "",
        "1.1 Light-Dependent Reactions",
        "",
        "The light-dependent reactions take place in the thylakoid membrane of the chloroplast. "
        "They use light energy absorbed by chlorophyll to split water and produce ATP and NADPH. "
        "Oxygen is released as a by-product of the light-dependent reactions.",
        "",
        "ATP is a molecule that stores and transfers chemical energy within cells. NADPH is a "
        "carrier molecule that supplies electrons. Both ATP and NADPH are then used by the "
        "Calvin cycle.",
        "",
        "2",
    ],
    [
        "Biology 101",
        "",
        "1.2 The Calvin Cycle",
        "",
        "The Calvin cycle is a series of reactions in the stroma that fixes carbon dioxide into "
        "glucose. The Calvin cycle uses the ATP and NADPH made by the light-dependent reactions. "
        "Carbon fixation is the first stage of the Calvin cycle.",
        "",
        "Carbon fixation is the process of attaching carbon dioxide to an organic molecule. The "
        "enzyme that performs carbon fixation is called rubisco. The Calvin cycle repeats to "
        "build one molecule of glucose from six molecules of carbon dioxide.",
        "",
        "3",
    ],
    [
        "Biology 101",
        "",
        "2 Cellular Respiration",
        "",
        "Cellular respiration is the process by which cells break down glucose to release energy "
        "as ATP. Cellular respiration depends on photosynthesis, because photosynthesis produces "
        "the glucose that cellular respiration breaks down.",
        "",
        "Glycolysis is the first stage of cellular respiration and splits glucose into two "
        "molecules of pyruvate. The mitochondrion is the organelle where most ATP is made during "
        "cellular respiration.",
        "",
        "4",
    ],
]


@pytest.fixture(scope="session")
def sample_pdf() -> bytes:
    return make_pdf(SAMPLE_COURSE)


@pytest.fixture(scope="session")
def pdf_factory() -> Callable[[list[list[str]]], bytes]:
    return make_pdf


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


# --- auth + app --------------------------------------------------------------------------------

ISSUER, AUDIENCE = "prizma-core", "prizma"


@pytest.fixture(scope="session")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="session")
def settings() -> ContentSettings:
    return ContentSettings(
        _env_file=None,
        env="test",
        database_url=TEST_DATABASE_URL,
        max_upload_bytes=200_000,
        max_pages=10,
        events_max_seconds=0.3,
        llm_primary_key="",
        llm_fallback_url="",
    )


class FakeCore:
    """core-service as content-service sees it: classes, MI profiles, open levels, API keys."""

    def __init__(self) -> None:
        self.down = False
        self.teachers: dict[str, str] = {}  # class id -> teacher
        self.members: dict[str, set[str]] = {}
        self.class_profiles: dict[str, list[float]] = {}
        self.class_groups: dict[str, list[list[float]]] = {}
        self.profiles: dict[str, list[float]] = {}
        self.unlocked = {"data", "information"}
        self.keys: dict[str, list[str]] = {}  # raw key -> scopes
        self.calls: list[str] = []
        self.erased: set[str] = set()  # accounts

    def add_class(self, teacher: str, *students: str) -> str:
        cid = str(uuid.uuid4())
        self.teachers[cid], self.members[cid] = teacher, set(students)
        return cid

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append(path)
        if self.down:
            raise httpx.ConnectError("refused")
        if path == "/api-keys/active":
            return httpx.Response(
                200,
                json=[
                    {
                        "name": raw,
                        "key_hash": hashlib.sha256(raw.encode()).hexdigest(),
                        "scopes": scopes,
                        "expires_at": "2999-01-01T00:00:00+00:00",
                    }
                    for raw, scopes in self.keys.items()
                ],
            )
        token = request.headers["authorization"].removeprefix("Bearer ")
        sub = jwt.decode(token, options={"verify_signature": False})["sub"]
        if sub in self.erased:
            return httpx.Response(401)
        _, root, *rest = path.split("/")
        if root == "classes":
            cid = rest[0]
            if sub != self.teachers.get(cid) and sub not in self.members.get(cid, ()):
                return httpx.Response(404)
            if len(rest) == 1:
                mine = {
                    "is_teacher": sub == self.teachers[cid],
                    "my_scores": self.profiles.get(sub),
                }
                return httpx.Response(200, json=mine)
            scores = self.class_profiles.get(cid)
            if scores is None:
                return httpx.Response(404)
            groups = [{"scores": g} for g in self.class_groups.get(cid, [scores])]
            return httpx.Response(200, json={"scores": scores, "groups": groups})
        if root == "mi-test":
            scores = self.profiles.get(sub)
            if scores is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"scores": [{"score": s} for s in scores]})
        levels = [
            {"level": lv, "unlocked": lv in self.unlocked}
            for lv in ("data", "information", "knowledge", "wisdom")
        ]
        return httpx.Response(200, json={"levels": levels})


@pytest.fixture
def core() -> FakeCore:
    return FakeCore()


@pytest.fixture
def app(
    settings: ContentSettings,
    signing_key: rsa.RSAPrivateKey,
    core: FakeCore,
    sessionmaker: async_sessionmaker[AsyncSession],
) -> FastAPI:
    kid = jwk_thumbprint(signing_key.public_key())
    verifier = JWTVerifier(StaticKeyProvider({kid: signing_key.public_key()}), ISSUER, AUDIENCE)
    app = create_app(settings, verifier=verifier)

    async def override() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as s:
            yield s

    app.dependency_overrides[get_session] = override
    http = httpx.AsyncClient(transport=httpx.MockTransport(core.handler))
    app.state.core = CoreClient(http, "http://core.test")
    app.state.keys = KeyStore(http, "http://core.test", "own-key")
    return app


class Api:
    """Test helper: mint tokens and call the content API (importlib mode can't import conftest)."""

    def __init__(self, client: httpx.AsyncClient, key: rsa.RSAPrivateKey) -> None:
        self.client = client
        self.key = key
        self.kid = jwk_thumbprint(key.public_key())

    def token(self, role: str = "student", sub: str | None = None, **overrides: Any) -> str:
        now = int(time.time())
        claims = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": sub or str(uuid.uuid4()),
            "role": role,
            "iat": now,
            "exp": now + 900,
            "jti": uuid.uuid4().hex,
        } | overrides
        return jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": self.kid})

    @staticmethod
    def bearer(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    async def upload(
        self,
        token: str,
        data: bytes,
        *,
        filename: str = "course.pdf",
        content_type: str = "application/pdf",
        **form: str,
    ) -> httpx.Response:
        return await self.client.post(
            "/courses",
            headers=self.bearer(token),
            files={"file": (filename, data, content_type)},
            data=form,
        )


@pytest.fixture
async def api(app: FastAPI, signing_key: rsa.RSAPrivateKey) -> AsyncIterator[Api]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield Api(client, signing_key)


# --- fake LLM (OpenAI-compatible) -------------------------------------------------------------


class FakeLLM:
    """Answers the concept and format calls from the request itself; counts calls by schema."""

    CONCEPTS = ("photosynthesis", "calvin cycle", "cellular respiration", "glycolysis", "atp")

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.format_response: httpx.Response | None = None  # e.g. a 429 to simulate quota
        self.quiz_response: httpx.Response | None = None
        self.thin = False  # write one short block per format
        self.drop: set[tuple[str, str]] = set()  # pairs the "model" forgets to return

    def client(self) -> LLMClient:
        async def no_sleep(_: float) -> None:
            return None

        return LLMClient(
            [
                LLMEndpoint("primary", "https://groq.test/v1", "big", 5, "key", True),
                LLMEndpoint("secondary", "https://groq.test/v1", "small", 5, "key", True),
                LLMEndpoint("fallback", "http://ollama.test/v1", "local", 5),
            ],
            httpx.AsyncClient(transport=httpx.MockTransport(self.handler)),
            sleep=no_sleep,
        )

    def count(self, prefix: str) -> int:
        return sum(1 for c in self.calls if c.startswith(prefix))

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        name = body["response_format"]["json_schema"]["name"]
        self.calls.append(name)
        user = body["messages"][1]["content"]
        if name.startswith("course_concepts"):
            data = self._concepts(user)
        elif name == "quiz":
            if self.quiz_response is not None:
                return self.quiz_response
            data = self._quiz(user)
        else:
            if self.format_response is not None:
                return self.format_response
            data = self._formats(user)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(data)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 120},
            },
        )

    @staticmethod
    def _quiz(user: str) -> dict:
        questions = []
        seen = user.count("\n- ")  # an exam lists the questions it must not repeat
        for n, name in re.findall(r'<concept n="(\d+)" name="([^"]+)">', user):
            for i in range(3):
                questions.append(
                    {
                        "concept": int(n),
                        "stem": f"New{seen} question{seen} {i} on{seen} {name}?"
                        if seen
                        else f"Question {i} about {name}: which one is right?",
                        "answer": f"right {name}",
                        "distractors": [f"wrong {name} {k}" for k in "abc"],
                        "explanation": f"The course says so about {name}.",
                    }
                )
        return {"questions": questions}

    def _concepts(self, digest: str) -> dict:
        ids = {}
        for line in digest.splitlines():
            if line.startswith("c") and " | " in line:
                cid, term = line.split(" | ")[:2]
                ids[term.lower()] = cid
        concepts = [
            {"id": ids[t], "name": "", "definition": "", "prerequisites": [], "merge": []}
            for t in self.CONCEPTS
            if t in ids
        ]
        for c in concepts:
            if c["id"] == ids.get("glycolysis"):
                c["prerequisites"] = [ids["cellular respiration"]]
        return {"concepts": concepts}

    def _formats(self, user: str) -> dict:
        from content_service.pipeline.generate import PROMPTS

        wanted = re.findall(r"\((\w+), (\w+)\)", user.split("(intelligence, level):")[1])
        chunks = [int(c) for c in re.findall(r"\[c(\d+)\]", user)]
        source = re.search(r"\[c\d+\] ([^\[]{0,120})", user).group(1).strip()
        text = source if self.thin else " ".join([source] * 5)

        def block(kind: str) -> dict:
            made = {"kind": kind, "heading": "", "text": "", "items": []}
            if kind in ("paragraph", "mnemonic", "analogy"):
                made["text"] = text
            elif kind == "diagram":
                made["text"] = 'flowchart TD\n  A["Light"] --> B["Glucose"]'
            elif kind == "table":
                made["items"] = ["Term | Meaning"] + [f"Row {i} | {source[:90]}" for i in range(5)]
            else:
                made["items"] = [text[:280]]
            return made

        formats = []
        for intel, level in wanted:
            if (intel, level) in self.drop:
                continue
            kinds = PROMPTS.intelligences[intel]["blocks"][: 1 if self.thin else 3]
            formats.append(
                {
                    "intelligence": intel,
                    "level": level,
                    "title": f"{intel} {level}",
                    "blocks": [block(kind) for kind in kinds],
                    "source_chunks": chunks[:1],
                }
            )
        return {"formats": formats}


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture(scope="session")
def scan_pdf() -> Callable[..., bytes]:
    return make_scan
