import asyncio
import random
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import select, update

from content_service import jobqueue
from content_service.cache import DbCache
from content_service.erase import erase_courses
from content_service.models import AdaptedOutput, Course, Job, LLMCacheEntry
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
        graph = build_graph(llm, cache)
        return Worker(s, sessionmaker, graph, generator, worker_id="test", llm=llm, cache=cache)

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
    assert await _drain(worker_factory(fake_llm.client())) == 3  # analysis, formats, first quiz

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


async def test_deeper_level_generated_on_demand_once(
    api, sample_pdf, worker_factory, fake_llm, core
):
    core.unlocked.add("knowledge")
    token, body = await _upload(api, sample_pdf)
    h, cid = api.bearer(token), body["course_id"]
    worker = worker_factory(fake_llm.client())
    await _drain(worker)

    r = await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)
    assert r.status_code == 202
    pending = r.json()
    assert pending["status"] == "generating" and pending["ready_sections"] == 0
    again = (await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)).json()
    assert (
        again["job_ids"] == pending["job_ids"] and len(again["job_ids"]) == 1
    )  # asking twice queues one job

    calls = fake_llm.count("lesson_formats")
    assert await _drain(worker) == 1
    assert fake_llm.count("lesson_formats") > calls
    r = await api.client.get(f"/lessons/{cid}/levels/knowledge", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "complete"


async def test_sections_are_written_as_they_are_read(
    api, pdf_factory, worker_factory, fake_llm, session
):
    words = ["enzyme", "cell", "light", "water", "leaf", "root", "seed", "energy", "sugar"]
    rng = random.Random(1)  # noqa: S311
    pages = [
        [" ".join(f"The {' '.join(rng.choices(words, k=9))} grows." for _ in range(85))]
        for _ in range(10)
    ]
    pdf = pdf_factory(pages)
    token, body = await _upload(api, pdf)
    h, cid = api.bearer(token), body["course_id"]
    worker = worker_factory(fake_llm.client())
    await _drain(worker)

    async def read(section: int, level: str = "data"):
        r = await api.client.get(f"/lessons/{cid}/levels/{level}?section={section}", headers=h)
        made = [s["ord"] for s in r.json()["sections"] if len(s["formats"]) == 3]
        return r.status_code, r.json()["status"], made

    total = len((await api.client.get(f"/lessons/{cid}", headers=h)).json()["sections"])
    assert total >= 7
    calls = fake_llm.count("lesson_formats")
    assert calls == 3  # nothing is spent on sections nobody has opened
    assert await read(0) == (200, "ready", [0, 1, 2])

    assert await read(1) == (202, "generating", [0, 1, 2])  # one ahead is missing
    assert await read(1) == (202, "generating", [0, 1, 2])  # polling queues nothing more
    assert await _drain(worker) == 1
    assert await read(1) == (200, "ready", [0, 1, 2, 3])
    assert await read(1, "information") == (200, "ready", [0, 1, 2, 3])  # written together

    assert (await read(6))[1] == "generating"  # a jump
    await _drain(worker)
    assert (await read(6))[2] == [0, 1, 2, 3, *range(6, min(total, 9))]
    jobs = list(await session.scalars(select(Job).where(Job.kind == "generate_formats")))
    assert [j.payload["reading"] for j in sorted(jobs, key=lambda j: j.created_at)] == [0, 1, 6]
    r = await api.client.get(f"/lessons/{cid}/levels/data?section=-1", headers=h)
    assert r.status_code == 422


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
    assert r.status_code == 202 and r.json()["job_ids"] == [str(gen.id)]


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


@pytest.mark.parametrize("crash", [True, False])
async def test_course_erased_while_its_job_runs(
    api, sample_pdf, worker_factory, fake_llm, sessionmaker, session, caplog, crash
):
    _, body = await _upload(api, sample_pdf)
    worker = worker_factory(fake_llm.client())
    await worker.run_once()  # the analysis queues the formats
    run = worker._execute

    async def erase_during(job, course_id):
        async with sessionmaker() as other:
            await erase_courses(other, Course.id == course_id)
            await other.commit()
        if crash:
            raise RuntimeError("foreign key violation")
        async with sessionmaker() as other:  # the job goes on writing for a moment
            other.add(
                AdaptedOutput(
                    cache_key="e" * 64,
                    text_hash="e" * 64,
                    intelligence="linguistic",
                    dikw_level="data",
                    prompt_version="v1",
                    content={},
                    model="m",
                )
            )
            await other.commit()
        return {}

    worker._execute = erase_during
    await worker.run_once()
    worker._execute = run
    assert await session.scalar(select(Job).where(Job.id == uuid.UUID(body["job_id"]))) is None
    assert await session.get(AdaptedOutput, "e" * 64) is None  # nothing of the PDF is left
    assert not [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]


async def test_heartbeat_written(worker_factory):
    worker = worker_factory()
    worker.beat()
    assert worker.heartbeat.exists()


# --- quizzes -------------------------------------------------------------------------------------


async def test_quiz_is_ready_and_hides_its_answers(
    api, app, core, sample_pdf, worker_factory, fake_llm
):
    token, body = await _upload(api, sample_pdf)
    h, path = api.bearer(token), f"/courses/{body['course_id']}/quizzes/data"
    early = await api.client.get(path, headers=h)
    assert early.status_code == 202 and early.json()["job_id"] is None  # not analysed yet
    await _drain(worker_factory(fake_llm.client()))

    r = await api.client.get(path, headers=h)
    assert r.status_code == 200
    quiz = r.json()
    assert quiz["status"] == "ready" and len(quiz["questions"]) == 12
    assert set(quiz["questions"][0]) == {"id", "concept_id", "concept", "stem", "options"}
    assert "correct" not in r.text and "explanation" not in r.text

    internal = f"/internal/quizzes/{quiz['quiz_id']}"
    core.keys = {"core": ["quiz:read"], "other": ["predict:read"]}
    await app.state.keys.refresh()
    assert (await api.client.get(internal, headers=h)).status_code == 401  # a user's token
    assert (await api.client.get(internal, headers={"X-API-Key": "other"})).status_code == 403
    key = (await api.client.get(internal, headers={"X-API-Key": "core"})).json()
    assert key["course_id"] == body["course_id"] and key["level"] == "data"
    for shown, graded in zip(quiz["questions"], key["questions"], strict=True):
        assert shown["id"] == graded["id"] and graded["page"] >= 1
        assert shown["options"][graded["correct"]].startswith("right")
    missing = await api.client.get(
        f"/internal/quizzes/{uuid.uuid4()}", headers={"X-API-Key": "core"}
    )
    assert missing.status_code == 404


async def test_quiz_written_once_on_demand(api, sample_pdf, worker_factory, fake_llm):
    token, body = await _upload(api, sample_pdf)
    h, path = api.bearer(token), f"/courses/{body['course_id']}/quizzes/information"
    worker = worker_factory(fake_llm.client())
    await _drain(worker)
    first, second = [(await api.client.get(path, headers=h)).json() for _ in range(2)]
    assert first["status"] == "generating" and first["job_id"] == second["job_id"]
    assert await _drain(worker) == 1
    assert (await api.client.get(path, headers=h)).status_code == 200
    assert fake_llm.count("quiz") == 2


async def test_failed_quiz_is_not_queued_on_every_poll(
    api, sample_pdf, worker_factory, fake_llm, session
):
    token, body = await _upload(api, sample_pdf)
    h, path = api.bearer(token), f"/courses/{body['course_id']}/quizzes/information"
    await _drain(worker_factory(fake_llm.client()))
    job_id = uuid.UUID((await api.client.get(path, headers=h)).json()["job_id"])
    now = datetime.now(UTC)
    failed = update(Job).where(Job.id == job_id)
    await session.execute(failed.values(status="failed", updated_at=now))
    await session.commit()
    assert (await api.client.get(path, headers=h)).json()["status"] == "failed"
    await session.execute(failed.values(status="failed", updated_at=now - timedelta(minutes=6)))
    await session.commit()
    later = (await api.client.get(path, headers=h)).json()
    assert later["status"] == "generating" and later["job_id"] != str(job_id)


async def test_quiz_waits_for_the_quota(api, sample_pdf, worker_factory, fake_llm, session):
    fake_llm.quiz_response = httpx.Response(429, headers={"retry-after": "900"})
    await _upload(api, sample_pdf)
    await _drain(worker_factory(fake_llm.client()))
    job = await session.scalar(select(Job).where(Job.kind == "generate_quiz"))
    await session.refresh(job)
    assert job.status == "queued" and job.attempts == 0


async def test_llm_answers_remember_their_owner(api, sample_pdf, worker_factory, fake_llm, session):
    sub = str(uuid.uuid4())
    await _upload(api, sample_pdf, api.token("teacher", sub))
    await _drain(worker_factory(fake_llm.client()))
    owners = set(await session.scalars(select(LLMCacheEntry.owner_id)))
    assert owners == {uuid.UUID(sub)}


async def test_lease_is_renewed_while_a_job_runs(worker_factory, session, sessionmaker):
    job = jobqueue.enqueue(session, "process_course", uuid.uuid4(), {})
    await session.commit()
    await jobqueue.claim(session, "w")
    old = datetime.now(UTC) - timedelta(hours=2)
    await session.execute(update(Job).where(Job.id == job.id).values(locked_at=old))
    await session.commit()
    worker = worker_factory()
    worker.running.add(job.id)
    task = asyncio.create_task(worker.keep_alive())
    await asyncio.sleep(0.3)
    worker.stop.set()
    await task
    await session.refresh(job)
    assert job.status == "running" and job.locked_at > datetime.now(UTC) - timedelta(minutes=1)
    assert worker.heartbeat.exists()


async def test_a_concept_list_cut_off_is_asked_again_shorter_not_locally(
    api, sample_pdf, worker_factory, fake_llm
):
    original, hosts = fake_llm.handler, []

    def handler(request):
        hosts.append(request.url.host)
        if '"course_concepts"' in request.content.decode():
            cut = {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
            return httpx.Response(200, json=cut)
        return original(request)

    fake_llm.handler = handler
    token, body = await _upload(api, sample_pdf)
    await _drain(worker_factory(fake_llm.client()))
    course = await api.client.get(f"/courses/{body['course_id']}", headers=api.bearer(token))
    assert course.json()["concept_source"] == "primary"
    assert "ollama.test" not in hosts  # the local model takes minutes
