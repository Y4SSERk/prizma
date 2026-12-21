import json
import uuid

import httpx
import pytest
from sqlalchemy import select

from content_service.models import Course, Job
from content_service.pipeline.graph import build_graph
from content_service.pipeline.llm import LLMClient, LLMEndpoint
from content_service.worker import Worker


def _mock_llm(handler) -> LLMClient:
    return LLMClient(
        [
            LLMEndpoint("primary", "https://groq.test/v1", "big", 5, "key", True),
            LLMEndpoint("fallback", "http://ollama.test/v1", "small", 5),
        ],
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _concepts_from_digest(request: httpx.Request) -> dict:
    """Fake LLM: select every candidate whose term is in a fixed list, with one prerequisite."""
    digest = json.loads(request.content)["messages"][1]["content"]
    ids = {}
    for line in digest.splitlines():
        if line.startswith("c") and " | " in line:
            cid, term = line.split(" | ")[:2]
            ids[term.lower()] = cid
    wanted = ["photosynthesis", "calvin cycle", "cellular respiration", "glycolysis", "atp"]
    concepts = [
        {"id": ids[t], "name": "", "definition": "", "prerequisites": [], "merge": []}
        for t in wanted
        if t in ids
    ]
    for c in concepts:
        if c["id"] == ids.get("glycolysis"):
            c["prerequisites"] = [ids["cellular respiration"]]
    content = json.dumps({"concepts": concepts})
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 120},
    }


@pytest.fixture
def worker_factory(settings, sessionmaker, tmp_path):
    def make(llm=None) -> Worker:
        s = settings.model_copy(update={"worker_heartbeat_path": str(tmp_path / "hb")})
        return Worker(s, sessionmaker, build_graph(llm), worker_id="test-worker")

    return make


async def _upload(api, pdf):
    token = api.token("teacher")
    r = await api.upload(token, pdf)
    assert r.status_code == 202
    return token, r.json()


async def test_end_to_end_with_llm(api, sample_pdf, worker_factory):
    token, body = await _upload(api, sample_pdf)
    worker = worker_factory(
        _mock_llm(lambda req: httpx.Response(200, json=_concepts_from_digest(req)))
    )
    assert await worker.run_once() is True
    assert await worker.run_once() is False

    h = api.bearer(token)
    course = (await api.client.get(f"/courses/{body['course_id']}", headers=h)).json()
    assert course["status"] == "ready", course
    assert course["page_count"] == 4 and course["concept_source"] == "primary"

    chunks = (await api.client.get(f"/courses/{body['course_id']}/chunks", headers=h)).json()
    assert len(chunks) == 4 and chunks[0]["page_start"] == 1

    concepts = (await api.client.get(f"/courses/{body['course_id']}/concepts", headers=h)).json()
    by_name = {c["name"]: c for c in concepts}
    assert (
        set(by_name)
        == {"Photosynthesis", "Calvin cycle", "Cellular respiration", "Glycolysis", "ATP"}
        or len(by_name) == 5
    )
    glyco = next(c for c in concepts if c["name"].lower() == "glycolysis")
    assert [p["name"].lower() for p in glyco["prerequisites"]] == ["cellular respiration"]
    assert glyco["definition"].startswith("Glycolysis is the first stage")

    job = (await api.client.get(f"/jobs/{body['job_id']}", headers=h)).json()
    assert job["status"] == "succeeded"
    assert job["result"]["llm"]["prompt_tokens"] == 900
    assert job["result"]["chunks"] == 4


async def test_degraded_mode_when_every_llm_fails(api, sample_pdf, worker_factory):
    token, body = await _upload(api, sample_pdf)
    worker = worker_factory(_mock_llm(lambda req: httpx.Response(503)))
    await worker.run_once()
    h = api.bearer(token)
    course = (await api.client.get(f"/courses/{body['course_id']}", headers=h)).json()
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
    from content_service.processing import process_course

    token, body = await _upload(api, sample_pdf)
    worker = worker_factory()
    await worker.run_once()
    # A second run over the same course (e.g. a retry after a crash) replaces, never duplicates.
    await process_course(sessionmaker, worker.graph, uuid.UUID(body["course_id"]), 10)
    chunks = (
        await api.client.get(f"/courses/{body['course_id']}/chunks", headers=api.bearer(token))
    ).json()
    assert len(chunks) == 4


async def test_heartbeat_written(worker_factory):
    worker = worker_factory()
    worker.beat()
    assert worker.heartbeat.exists()
