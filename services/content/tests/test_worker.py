import asyncio
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import select

from content_service.cache import DbCache
from content_service.models import Course, Job
from content_service.pipeline.generate import FormatGenerator
from content_service.pipeline.graph import build_graph
from content_service.processing import process_course
from content_service.worker import Worker

INTEL = ["linguistic", "logical_mathematical", "spatial"]  # default profile's top 3


class SerialCache(DbCache):
    """Tests run every session on one connection (rolled back at the end), which cannot serve
    two queries at once; production uses a pool. Serialize the concurrent section lookups."""

    def __init__(self, sessionmaker):
        super().__init__(sessionmaker)
        self.lock = asyncio.Lock()

    async def get_formats(self, keys):
        async with self.lock:
            return await super().get_formats(keys)

    async def put_formats(self, rows):
        async with self.lock:
            return await super().put_formats(rows)


@pytest.fixture
def worker_factory(settings, sessionmaker, tmp_path):
    def make(llm=None) -> Worker:
        s = settings.model_copy(update={"worker_heartbeat_path": str(tmp_path / "hb")})
        cache = SerialCache(sessionmaker)
        generator = FormatGenerator(llm, cache, max_wait=60)
        return Worker(s, sessionmaker, build_graph(llm, cache), generator, worker_id="test")

    return make


async def _drain(worker: Worker) -> int:
    n = 0
    while await worker.run_once():
        n += 1
    return n


async def _upload(api, pdf, token=None):
    token = token or api.token("teacher")
    r = await api.upload(token, pdf)
    assert r.status_code == 202, r.text
    return token, r.json()


async def test_upload_to_first_formats(api, sample_pdf, worker_factory, fake_llm):
    token, body = await _upload(api, sample_pdf)
    h, cid = api.bearer(token), body["course_id"]
    assert await _drain(worker_factory(fake_llm.client())) == 2  # analysis, then formats

    course = (await api.client.get(f"/courses/{cid}", headers=h)).json()
    assert course["status"] == "ready" and course["concept_source"] == "primary"
    concepts = (await api.client.get(f"/courses/{cid}/concepts", headers=h)).json()
    glyco = next(c for c in concepts if c["name"].lower() == "glycolysis")
    assert [p["name"].lower() for p in glyco["prerequisites"]] == ["cellular respiration"]

    overview = (await api.client.get(f"/lessons/{cid}", headers=h)).json()
    total = len(overview["sections"])
    assert overview["intelligences"] == INTEL
    assert overview["levels"]["data"] == {
        "ready_sections": total,
        "total_sections": total,
        "job_id": None,
    }
    assert overview["levels"]["knowledge"]["ready_sections"] == 0

    r = await api.client.get(f"/lessons/{cid}/levels/information", headers=h)
    assert r.status_code == 200
    level = r.json()
    assert level["status"] == "complete" and level["ready_sections"] == total
    first = level["sections"][0]
    assert [f["intelligence"] for f in first["formats"]] == INTEL
    assert first["formats"][0]["blocks"] and first["formats"][0]["source_chunks"]

    job = (await api.client.get(f"/jobs/{body['job_id']}", headers=h)).json()
    follow_up = job["result"]["generate_job_id"]
    gen_job = (await api.client.get(f"/jobs/{follow_up}", headers=h)).json()
    assert gen_job["status"] == "succeeded"
    assert gen_job["result"]["generated"] == 6 * total and gen_job["result"]["missing"] == 0


async def test_deeper_level_generated_on_demand_once(api, sample_pdf, worker_factory, fake_llm):
    token, body = await _upload(api, sample_pdf)
    h, cid = api.bearer(token), body["course_id"]
    worker = worker_factory(fake_llm.client())
    await _drain(worker)

    r = await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)
    assert r.status_code == 202
    pending = r.json()
    assert pending["status"] == "generating" and pending["ready_sections"] == 0
    again = (await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)).json()
    assert again["job_id"] == pending["job_id"]  # asking twice queues one job

    calls = fake_llm.count("lesson_formats")
    assert await _drain(worker) == 1
    assert fake_llm.count("lesson_formats") > calls
    r = await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "complete"


async def test_reupload_costs_zero_llm_calls(api, sample_pdf, worker_factory, fake_llm):
    token, _ = await _upload(api, sample_pdf)
    worker = worker_factory(fake_llm.client())
    await _drain(worker)
    before = len(fake_llm.calls)

    _, body = await _upload(api, sample_pdf, token)
    await _drain(worker)
    assert len(fake_llm.calls) == before  # concepts and formats both served from the cache
    h = api.bearer(token)
    course = (await api.client.get(f"/courses/{body['course_id']}", headers=h)).json()
    assert course["status"] == "ready"
    lesson = await api.client.get(f"/lessons/{body['course_id']}/levels/data", headers=h)
    assert lesson.status_code == 200
    job = (await api.client.get(f"/jobs/{body['job_id']}", headers=h)).json()
    assert job["result"]["llm"]["cache_hit"] is True


async def test_quota_exhausted_defers_without_spending_attempts(
    api, sample_pdf, worker_factory, fake_llm, session
):
    fake_llm.format_response = httpx.Response(429, headers={"retry-after": "1800"})
    token, body = await _upload(api, sample_pdf)
    await _drain(worker_factory(fake_llm.client()))

    h = api.bearer(token)
    first = (await api.client.get(f"/jobs/{body['job_id']}", headers=h)).json()
    gen = await session.get(Job, uuid.UUID(first["result"]["generate_job_id"]))
    await session.refresh(gen)
    assert gen.status == "queued" and gen.attempts == 0
    assert (gen.run_after - datetime.now(UTC)).total_seconds() > 1700
    assert gen.result["deferrals"] == 1 and gen.result["missing"] > 0
    course = (await api.client.get(f"/courses/{body['course_id']}", headers=h)).json()
    assert course["status"] == "ready"  # analysis done; only formats wait for the quota
    r = await api.client.get(f"/lessons/{body['course_id']}/levels/data", headers=h)
    assert r.status_code == 202 and r.json()["job_id"] == str(gen.id)


async def test_degraded_mode_when_every_llm_fails(api, sample_pdf, worker_factory):
    def down(request):
        return httpx.Response(503)

    from content_service.pipeline.llm import LLMClient, LLMEndpoint

    llm = LLMClient(
        [LLMEndpoint("primary", "https://groq.test/v1", "big", 5, "key", True)],
        httpx.AsyncClient(transport=httpx.MockTransport(down)),
    )
    token, body = await _upload(api, sample_pdf)
    await _drain(worker_factory(llm))
    course = (
        await api.client.get(f"/courses/{body['course_id']}", headers=api.bearer(token))
    ).json()
    assert course["status"] == "ready" and course["concept_source"] == "degraded"
    assert course["concept_count"] > 5


async def test_unreadable_pdf_fails_without_retry(api, worker_factory, session):
    _, body = await _upload(api, b"%PDF-1.4 truncated garbage")
    await worker_factory().run_once()
    job = await session.get(Job, uuid.UUID(body["job_id"]))
    await session.refresh(job)
    assert job.status == "failed" and job.attempts == 1
    course = await session.scalar(select(Course).where(Course.id == uuid.UUID(body["course_id"])))
    await session.refresh(course)
    assert course.status == "failed" and "unreadable" in course.error


async def test_too_many_pages_rejected(api, pdf_factory, worker_factory, settings):
    pdf = pdf_factory(
        [["Plenty of words on this page to count as text."]] * (settings.max_pages + 1)
    )
    token, body = await _upload(api, pdf)
    await worker_factory().run_once()
    course = (
        await api.client.get(f"/courses/{body['course_id']}", headers=api.bearer(token))
    ).json()
    assert course["status"] == "failed" and "limit" in course["error"]


async def test_retry_is_idempotent(api, sample_pdf, worker_factory, sessionmaker):
    token, body = await _upload(api, sample_pdf)
    worker = worker_factory()
    await worker.run_once()
    # A second run over the same course (e.g. a retry after a crash) replaces, never duplicates.
    await process_course(sessionmaker, worker.graph, uuid.UUID(body["course_id"]), 10)
    h = api.bearer(token)
    chunks = (await api.client.get(f"/courses/{body['course_id']}/chunks", headers=h)).json()
    assert len(chunks) == 4
    overview = (await api.client.get(f"/lessons/{body['course_id']}", headers=h)).json()
    assert [s["ord"] for s in overview["sections"]] == list(range(len(overview["sections"])))


async def test_heartbeat_written(worker_factory):
    worker = worker_factory()
    worker.beat()
    assert worker.heartbeat.exists()
