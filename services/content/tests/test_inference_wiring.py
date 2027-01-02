"""Embeddings, tags, near-duplicate reuse and the faithfulness check, with a fake service."""

import asyncio
import json
import uuid

import httpx
import pytest
from sqlalchemy import select

from content_service.annotate import annotate_course, exact_tokens
from content_service.cache import DbCache, MemoryCache
from content_service.inference import InferenceClient, InferenceUnavailable
from content_service.models import AdaptedOutput, Chunk, Section
from content_service.pipeline import faithfulness
from content_service.pipeline.chunking import build_chunks, to_blocks
from content_service.pipeline.generate import FormatGenerator, build_sections, summarize
from content_service.pipeline.graph import build_graph
from content_service.pipeline.pdf import extract_pages
from content_service.worker import Worker

INTEL = ["linguistic", "logical_mathematical", "spatial"]


class FakeInference:
    """Deterministic service: the vector depends on the words, entailment on a chosen answer."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.dikw_ready = True
        self.entail = 0.9
        self.down = False

    def client(self, **kw) -> InferenceClient:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return InferenceClient(http, "http://inference.test/", "k", **kw)

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        assert request.headers["X-API-Key"] == "k"
        body = json.loads(request.content)
        path = request.url.path
        self.calls.append(path)
        if path == "/embed":
            vectors = [self.vector(t) for t in body["texts"]]
            return httpx.Response(200, json={"model_version": "fake", "vectors": vectors})
        if path == "/predict/dikw":
            if not self.dikw_ready:
                return httpx.Response(503, json={"detail": "no DIKW model promoted yet"})
            preds = [{"level": "information"} for _ in body["embeddings"]]
            return httpx.Response(200, json={"model_version": "1", "predictions": preds})
        preds = [{"probabilities": {"entailment": self.entail}} for _ in body["pairs"]]
        return httpx.Response(200, json={"model_version": "1", "predictions": preds})

    @staticmethod
    def vector(text: str) -> list[float]:
        v = [0.0] * 64
        for word in text.lower().split():
            v[sum(map(ord, word)) % 64] += 1
        norm = sum(x * x for x in v) ** 0.5
        return [x / norm for x in v]


@pytest.fixture
def service() -> FakeInference:
    return FakeInference()


@pytest.fixture
def make_worker(settings, sessionmaker, tmp_path):
    def make(llm, inference) -> Worker:
        s = settings.model_copy(update={"worker_heartbeat_path": str(tmp_path / "hb")})
        cache = DbCache(sessionmaker)
        generator = FormatGenerator(llm, cache, max_wait=60, nli=inference)
        original, lock = generator.ensure_section, asyncio.Lock()

        async def serial(*args):  # the tests share one database connection
            async with lock:
                return await original(*args)

        generator.ensure_section = serial
        graph = build_graph(llm, cache)
        return Worker(s, sessionmaker, graph, generator, worker_id="t", inference=inference)

    return make


async def _run(api, pdf, worker, token=None):
    token = token or api.token("teacher")
    r = await api.upload(token, pdf)
    assert r.status_code == 202, r.text
    while await worker.run_once():
        pass
    return token, uuid.UUID(r.json()["course_id"])


async def _chunks(session, course_id):
    query = select(Chunk).where(Chunk.course_id == course_id).order_by(Chunk.ord)
    return list(await session.scalars(query.execution_options(populate_existing=True)))


async def test_lesson_stores_embeddings_tags_and_faithfulness(
    api, sample_pdf, make_worker, fake_llm, service, session
):
    token, cid = await _run(api, sample_pdf, make_worker(fake_llm.client(), service.client()))
    chunks = await _chunks(session, cid)
    assert all(len(c.embedding) == 64 and c.embedder == "fake" for c in chunks)
    assert {c.dikw_level for c in chunks} == {"information"}
    level = await api.client.get(f"/lessons/{cid}/levels/data", headers=api.bearer(token))
    assert level.status_code == 200
    formats = [f for s in level.json()["sections"] for f in s["formats"]]
    assert all(f["flagged"] is False for f in formats)
    assert any(f["faithfulness"] == 1.0 for f in formats)


async def test_lesson_is_complete_while_inference_is_down_then_catches_up(
    api, sample_pdf, make_worker, fake_llm, service, session, sessionmaker
):
    service.down = True
    token, cid = await _run(api, sample_pdf, make_worker(fake_llm.client(), service.client()))
    r = await api.client.get(f"/lessons/{cid}/levels/data", headers=api.bearer(token))
    assert r.status_code == 200
    formats = [f for s in r.json()["sections"] for f in s["formats"]]
    # Claims made of the source's own words need no model; anything else stays unchecked.
    assert {f["faithfulness"] for f in formats} <= {None, 1.0}
    assert not any(f["flagged"] for f in formats)
    assert all(c.embedding is None for c in await _chunks(session, cid))

    service.down, service.dikw_ready = False, False  # up again, but no model promoted
    result = await annotate_course(sessionmaker, service.client(), cid, list(range(99)))
    assert result["embedded"] and not result["tagged"] and "inference_error" in result
    service.dikw_ready = True
    service.calls.clear()
    result = await annotate_course(sessionmaker, service.client(), cid, list(range(99)))
    assert result["tagged"] and service.calls == ["/predict/dikw"]  # nothing embedded twice


COURSE = (
    "Photosynthesis is the process by which green plants convert light energy into chemical energy "
    "stored in glucose. It takes place in the chloroplast, an organelle found in plant cells that "
    "contains a green pigment called chlorophyll. The pigment absorbs mostly blue and red light. "
    "A leaf of this species holds about 40 chloroplasts in every cell of its upper layer. "
)


async def _two_versions(api, pdf_factory, worker, second: str, same_owner: bool = True):
    text = COURSE * 3
    token, _ = await _run(api, pdf_factory([["1 Light", "", text]]), worker)
    other = token if same_owner else api.token("teacher")
    _, cid = await _run(api, pdf_factory([["1 Light", "", second]]), worker, other)
    return other, cid


async def test_near_duplicate_reuses_formats(
    api, pdf_factory, make_worker, fake_llm, service, session
):
    worker = make_worker(fake_llm.client(), service.client())
    edited = (COURSE * 3).replace("green plants", "most plants", 1)
    token, cid = await _two_versions(api, pdf_factory, worker, edited)
    assert fake_llm.count("lesson_formats") == 1  # the second course cost no format call
    section = await session.scalar(select(Section).where(Section.course_id == cid))
    assert section.reuse_hash and section.reuse_hash != section.text_hash
    r = await api.client.get(f"/lessons/{cid}/levels/data", headers=api.bearer(token))
    assert r.status_code == 200 and r.json()["status"] == "complete"


@pytest.mark.parametrize(
    ("old", "new"), [("about 40 chloroplasts", "about 70 chloroplasts"), ("absorbs", "not absorbs")]
)
async def test_a_changed_number_or_negation_is_not_a_duplicate(
    api, pdf_factory, make_worker, fake_llm, service, old, new
):
    worker = make_worker(fake_llm.client(), service.client())
    await _two_versions(api, pdf_factory, worker, (COURSE * 3).replace(old, new, 1))
    assert fake_llm.count("lesson_formats") == 2


async def test_near_duplicates_never_cross_owners(api, pdf_factory, make_worker, fake_llm, service):
    worker = make_worker(fake_llm.client(), service.client())
    edited = (COURSE * 3).replace("green plants", "most plants", 1)
    await _two_versions(api, pdf_factory, worker, edited, same_owner=False)
    assert fake_llm.count("lesson_formats") == 2


async def test_reused_format_points_at_the_right_chunks(
    api, pdf_factory, make_worker, fake_llm, service, session
):
    """The same section later in another course: chunk numbers differ, the position does not."""
    worker = make_worker(fake_llm.client(), service.client())
    text = COURSE * 3
    token, _ = await _run(api, pdf_factory([["1 Light", "", text]]), worker)
    intro = "Rivers carry sediment from mountains to the sea and build wide deltas there. " * 20
    pdf = pdf_factory([["1 Rivers", "", intro], ["2 Light", "", text]])
    _, cid = await _run(api, pdf, worker, token)
    r = await api.client.get(f"/lessons/{cid}/levels/data", headers=api.bearer(token))
    sections = list(await session.scalars(select(Section).where(Section.course_id == cid)))
    ords = {s.ord: s.chunk_ords for s in sections}
    for section in r.json()["sections"]:
        for fmt in section["formats"]:
            assert set(fmt["source_chunks"]) <= set(ords[section["ord"]])


def test_exact_tokens():
    assert exact_tokens("It is not 3.5 km, can't be 40") == ["3.5", "40", "n't", "not"]


# --- the check itself --------------------------------------------------------------------------


def fmt(*blocks) -> dict:
    return {
        "blocks": [{"kind": k, "heading": "", "text": t, "items": list(i)} for k, t, i in blocks]
    }


def test_claims_keep_only_factual_sentences():
    content = fmt(
        ("paragraph", "Chlorophyll absorbs mostly blue light. Why does it look green to us?", ()),
        ("bullets", "", ("You should draw a leaf now.", "Oxygen is released as a by-product.")),
        ("table", "", ("Term | Meaning", "ATP | a molecule that stores energy")),
        ("dialogue", "", ("Leaf: Oxygen is made of sunlight and joy.",)),
        ("paragraph", "The map shows five parts of the process.", ()),
        ("paragraph", "Read the arrows as cause and effect links here.", ()),
    )
    assert faithfulness.claims(content) == [
        "Chlorophyll absorbs mostly blue light.",
        "Oxygen is released as a by-product.",
        "ATP: a molecule that stores energy",
    ]


async def test_check_scores_each_format(service):
    source = "Chlorophyll absorbs mostly blue and red light. Oxygen is released as a by-product."
    good = fmt(("paragraph", "Chlorophyll absorbs mostly blue light.", ()))
    quasars = "Quasars emit strong radio bursts across galaxies."
    invented = fmt(("bullets", "", (quasars, "Pulsars rotate very quickly near black holes.")))
    single = fmt(("paragraph", quasars, ()))
    nothing = fmt(("activity", "", ("Draw a leaf.",)))
    service.entail = 0.1
    verdicts = await faithfulness.check(service.client(), [good, invented, nothing, single], source)
    assert [(v.score, v.ok) for v in verdicts] == [
        (1.0, True),
        (0.0, False),
        (None, True),
        (0.0, True),  # recorded, but one sentence does not reject a format
    ]
    assert verdicts[1].unsupported[0] == quasars
    assert faithfulness.fragments("Study the way things are (e.g. eBay auctions).") == [
        "Study the way things are (e.g. eBay auctions)."
    ]


class Rewriting:
    """An LLM whose first draft invents facts; the second is faithful when ``improves``."""

    def __init__(self, fake_llm, improves: bool) -> None:
        self.fake, self.improves, self.prompts = fake_llm, improves, []
        self.http = fake_llm.client()

    async def structured(self, *, user, parse, **kw):
        self.prompts.append(user)
        rows, call = await self.http.structured(user=user, parse=parse, **kw)
        if len(self.prompts) == 1 or not self.improves:
            for r in rows:
                text = "Quasars emit strong radio bursts. Pulsars rotate quickly near black holes."
                r.content["blocks"] = fmt(("paragraph", text, ()))["blocks"]
        return rows, call


def _section(pdf):
    return build_sections(build_chunks(to_blocks(extract_pages(pdf, 80))))[0]


@pytest.mark.parametrize("improves", [True, False])
async def test_unfaithful_format_is_regenerated_once_then_flagged(
    sample_pdf, fake_llm, service, improves
):
    service.entail = 0.1
    saved = []

    class Cache(MemoryCache):
        async def put_formats(self, rows):
            saved.extend(rows)
            await super().put_formats(rows)

    llm = Rewriting(fake_llm, improves)
    gen = FormatGenerator(llm, Cache(), nli=service.client())
    result = await gen.ensure_section(_section(sample_pdf), INTEL, ["data"], [])
    assert len(llm.prompts) == 2 and "Quasars emit" in llm.prompts[1]
    assert result.missing == [] and result.generated == 3
    summary = summarize([result])
    assert (summary["checked"], summary["regenerated"]) == (3, 3)
    assert summary["flagged"] == (0 if improves else 3)
    assert {r.flagged for r in saved} == {not improves}


async def test_quota_out_during_the_second_try_keeps_the_flagged_draft(
    sample_pdf, fake_llm, service
):
    service.entail = 0.1
    llm = Rewriting(fake_llm, improves=False)
    first = llm.structured

    async def once(**kw):
        out = await first(**kw)
        fake_llm.format_response = httpx.Response(429, headers={"retry-after": "1800"})
        return out

    llm.structured = once
    gen = FormatGenerator(llm, MemoryCache(), nli=service.client())
    result = await gen.ensure_section(_section(sample_pdf), INTEL, ["data"], [])
    assert (result.generated, result.flagged, result.missing) == (3, 3, [])


async def test_client_stops_calling_a_dead_service_for_a_while(service):
    now = [0.0]
    client = service.client(clock=lambda: now[0])
    service.down = True
    with pytest.raises(InferenceUnavailable):
        await client.embed(["a"])
    service.down = False
    with pytest.raises(InferenceUnavailable, match="recently"):
        await client.embed(["a"])
    assert service.calls == []
    now[0] = 61
    assert (await client.embed(["a"] * 40))[1] == "fake"
    assert service.calls == ["/embed", "/embed"]  # batches of 32


async def test_missing_dikw_model_does_not_disable_nli(service):
    client = service.client()
    service.dikw_ready = False
    with pytest.raises(InferenceUnavailable):
        await client.dikw([[1.0]])
    assert await client.entailment([("a", "b")]) == [0.9]


async def test_flag_is_stored(sessionmaker, session):
    from content_service.cache import FormatRow

    row = FormatRow("k" * 64, "t" * 64, "spatial", "data", "v", {}, "m", 0.25, True)
    await DbCache(sessionmaker).put_formats([row])
    saved = await session.get(AdaptedOutput, "k" * 64)
    assert (saved.faithfulness, saved.flagged) == (0.25, True)
