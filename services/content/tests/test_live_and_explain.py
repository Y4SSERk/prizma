"""Live progress over server-sent events, and a concept explained another way (F20)."""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, update

from content_service.cache import DbCache
from content_service.changes import STREAMS_PER_USER, Changes, TooManyStreams, announce
from content_service.db import make_engine, make_sessionmaker
from content_service.models import AdaptedOutput, Concept, Job
from content_service.pipeline.generate import FormatGenerator
from content_service.pipeline.graph import build_graph
from content_service.pipeline.routing import INTELLIGENCES
from content_service.worker import Worker

PROFILE = [0.9, 0.8, 0.7, 0.1, 0.6, 0.5, 0.2, 0.1, 0.1]
CHANGE = "event: change\ndata:\n\n"
NEXT_BEST = [INTELLIGENCES[4], INTELLIGENCES[5], INTELLIGENCES[6]]


@pytest.fixture
def work(settings, sessionmaker, tmp_path, fake_llm):
    async def drain() -> None:
        llm, cache = fake_llm.client(), DbCache(sessionmaker)
        quiet = settings.model_copy(update={"worker_heartbeat_path": str(tmp_path / "hb")})
        writer = FormatGenerator(llm, cache, max_wait=60, concurrency=1)
        graph = build_graph(llm, cache)
        worker = Worker(quiet, sessionmaker, graph, writer, worker_id="t", llm=llm, cache=cache)
        while await worker.run_once():
            pass

    return drain


@pytest.fixture
async def lesson(api, core, sample_pdf, work, session):
    """(owner's headers, course id, one of its concepts)"""
    owner = str(uuid.uuid4())
    core.profiles[owner] = PROFILE
    auth = api.bearer(api.token(sub=owner))
    made = (await api.upload(api.token(sub=owner), sample_pdf)).json()
    await work()
    concept = await session.scalar(
        select(Concept).where(Concept.course_id == uuid.UUID(made["course_id"])).limit(1)
    )
    return auth, made["course_id"], concept


# --- a concept explained another way -------------------------------------------------------------


async def test_a_concept_in_the_next_best_format(api, lesson, work, fake_llm, session):
    auth, course, concept = lesson
    url = f"/courses/{course}/concepts/{concept.id}/explanation"
    first = await api.client.get(url, headers=auth)
    assert (first.status_code, first.json()["status"]) == (202, "generating")
    again = await api.client.get(url, headers=auth)  # asking twice queues one job
    jobs = select(func.count()).select_from(Job).where(Job.kind == "explain_concept")
    assert again.status_code == 202 and await session.scalar(jobs) == 1

    await work()
    out = (await api.client.get(url, headers=auth)).json()
    assert (out["status"], out["concept"], out["intelligence"]) == (
        "ready",
        concept.name,
        NEXT_BEST[0],
    )
    assert out["format"]["intelligence"] == NEXT_BEST[0] and out["format"]["source_chunks"]

    calls = len(fake_llm.calls)
    assert (await api.client.get(url, headers=auth)).status_code == 200  # cached from now on
    assert len(fake_llm.calls) == calls
    other = (await api.client.get(f"{url}?way=1", headers=auth)).json()
    assert (other["status"], other["intelligence"]) == ("generating", NEXT_BEST[1])


async def test_the_page_about_a_concept_is_not_the_sections_page(api, lesson, work, session):
    auth, course, concept = lesson
    await api.client.get(f"/courses/{course}/concepts/{concept.id}/explanation", headers=auth)
    await work()
    rows = list(
        await session.scalars(
            select(AdaptedOutput).where(AdaptedOutput.intelligence == NEXT_BEST[0])
        )
    )
    assert len(rows) == 1
    section = await session.scalar(
        select(AdaptedOutput).where(AdaptedOutput.intelligence == INTELLIGENCES[0]).limit(1)
    )
    assert rows[0].text_hash == section.text_hash  # so that it is erased with the lesson
    assert (await api.client.delete(f"/courses/{course}", headers=auth)).status_code == 204
    assert await session.scalar(select(func.count()).select_from(AdaptedOutput)) == 0


async def test_who_may_ask_for_an_explanation(api, core, lesson):
    auth, course, concept = lesson
    url = f"/courses/{course}/concepts/{concept.id}/explanation"
    stranger = api.bearer(api.token())
    assert (await api.client.get(url, headers=stranger)).status_code == 404
    assert (await api.client.get(url)).status_code == 401
    unknown = f"/courses/{course}/concepts/{uuid.uuid4()}/explanation"
    assert (await api.client.get(unknown, headers=auth)).status_code == 404
    assert (await api.client.get(f"{url}?way=3", headers=auth)).status_code == 422
    assert (await api.client.get(f"{url}?level=magic", headers=auth)).status_code == 422


async def test_a_wait_for_the_quota_is_told(api, lesson, session):
    auth, course, concept = lesson
    url = f"/courses/{course}/concepts/{concept.id}/explanation"
    assert (await api.client.get(url, headers=auth)).json()["waits_until"] is None
    later = datetime.now(UTC) + timedelta(minutes=4)
    await session.execute(update(Job).where(Job.kind == "explain_concept").values(run_after=later))
    await session.commit()
    told = (await api.client.get(url, headers=auth)).json()["waits_until"]
    assert datetime.fromisoformat(told) == later


# --- live progress -------------------------------------------------------------------------------


async def test_events_need_access_to_the_course(api, lesson):
    auth, course, _ = lesson
    url = f"/courses/{course}/events"
    assert (await api.client.get(url)).status_code == 401
    assert (await api.client.get(url, headers=api.bearer(api.token()))).status_code == 404
    resp = await api.client.get(url, headers=auth)
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert set(resp.text.split("\n\n")) <= {CHANGE.strip(), ": waiting", ""}  # no data in it


async def test_a_commit_in_another_process_reaches_the_page(settings):
    """Through Postgres: what is announced is heard after the commit, and not before."""
    changes, course = Changes(settings.database_url), uuid.uuid4()
    listening = asyncio.create_task(changes.listen())
    engine = make_engine(settings.database_url, 1)
    stream = changes.stream(course, uuid.uuid4(), 30)
    try:
        await asyncio.wait_for(changes.listening.wait(), 10)
        assert "change" in await anext(stream)
        async with make_sessionmaker(engine)() as session:
            following = asyncio.create_task(anext(stream))
            await asyncio.sleep(0.5)
            await announce(session, uuid.uuid4())
            await announce(session, course)
            await asyncio.sleep(0.5)
            assert not following.done()
            await session.commit()
        assert "change" in await asyncio.wait_for(following, 5)
    finally:
        await stream.aclose()
        listening.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await listening
        await engine.dispose()
    assert not changes._waiting and not changes._users  # nothing is left of a closed page


async def test_changes_close_together_are_one_event():
    changes, course = Changes("postgresql+asyncpg://x:y@127.0.0.1/z"), uuid.uuid4()
    stream = changes.stream(course, uuid.uuid4(), 0.6)
    await anext(stream)
    for _ in range(5):
        changes.wake(course)
    assert [e async for e in stream].count(CHANGE) == 1


async def test_one_user_cannot_hold_every_connection():
    changes = Changes("postgresql+asyncpg://x:y@127.0.0.1/z")
    course, user = uuid.uuid4(), uuid.uuid4()
    with contextlib.ExitStack() as stack:
        for _ in range(STREAMS_PER_USER):
            stack.enter_context(changes.subscribe(course, user))
        with pytest.raises(TooManyStreams), changes.subscribe(course, user):
            pass
        assert [e async for e in changes.stream(course, user, 1)] == ["event: busy\ndata:\n\n"]
        with changes.subscribe(course, uuid.uuid4()):  # others are not affected
            pass
    with changes.subscribe(course, user):
        pass
