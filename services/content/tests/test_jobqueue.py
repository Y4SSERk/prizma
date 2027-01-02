import asyncio
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from content_service import jobqueue
from content_service.models import Job, JobStatus

OWNER = uuid.uuid4()


async def _enqueue(session, n=1, **kw):
    jobs = [jobqueue.enqueue(session, "process_course", OWNER, {"i": i}, **kw) for i in range(n)]
    await session.commit()
    return jobs


async def test_claim_marks_running_and_counts_attempt(session):
    (job,) = await _enqueue(session)
    claimed = await jobqueue.claim(session, "w1")
    assert claimed.id == job.id
    assert claimed.status == JobStatus.RUNNING
    assert claimed.attempts == 1 and claimed.locked_by == "w1"
    assert await jobqueue.claim(session, "w1") is None  # nothing left


async def test_claim_respects_run_after(session):
    (job,) = await _enqueue(session)
    await session.execute(
        update(Job).where(Job.id == job.id).values(run_after=datetime.now(UTC) + timedelta(hours=1))
    )
    await session.commit()
    assert await jobqueue.claim(session, "w1") is None


async def test_failure_retries_with_backoff_then_fails(session):
    (job,) = await _enqueue(session, max_attempts=2)
    claimed = await jobqueue.claim(session, "w1")
    assert await jobqueue.fail(session, claimed, "boom") is True
    await session.refresh(job)
    assert job.status == JobStatus.QUEUED and job.last_error == "boom"
    assert job.run_after > datetime.now(UTC) + timedelta(seconds=3)  # backoff 5 s

    await session.execute(update(Job).where(Job.id == job.id).values(run_after=datetime.now(UTC)))
    await session.commit()
    claimed = await jobqueue.claim(session, "w1")
    assert claimed.attempts == 2
    assert await jobqueue.fail(session, claimed, "boom again") is False
    await session.refresh(job)
    assert job.status == JobStatus.FAILED and job.finished_at is not None


async def test_non_retryable_failure_is_final(session):
    await _enqueue(session)
    claimed = await jobqueue.claim(session, "w1")
    assert await jobqueue.fail(session, claimed, "not a pdf", retryable=False) is False


async def test_complete_stores_result(session):
    await _enqueue(session)
    claimed = await jobqueue.claim(session, "w1")
    await jobqueue.complete(session, claimed.id, {"chunks": 4})
    await session.refresh(claimed)
    assert claimed.status == JobStatus.SUCCEEDED and claimed.result == {"chunks": 4}


async def test_stale_jobs_requeued_or_failed(session):
    a, b = await _enqueue(session, n=2)
    old = datetime.now(UTC) - timedelta(hours=1)
    await session.execute(
        update(Job)
        .where(Job.id.in_([a.id, b.id]))
        .values(status=JobStatus.RUNNING, locked_at=old, locked_by="dead", attempts=1)
    )
    await session.execute(update(Job).where(Job.id == b.id).values(attempts=3))
    await session.commit()
    assert await jobqueue.requeue_stale(session, lease_seconds=600) == 1
    await session.refresh(a)
    await session.refresh(b)
    assert a.status == JobStatus.QUEUED and a.locked_by is None
    assert b.status == JobStatus.FAILED and "lease expired" in b.last_error


async def test_concurrent_workers_never_share_a_job(database_url):
    """Real commits on separate connections: SKIP LOCKED must hand out each job once."""
    engine = create_async_engine(database_url, poolclass=NullPool)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    owner = uuid.uuid4()
    try:
        async with maker() as s:
            for i in range(10):
                jobqueue.enqueue(s, "process_course", owner, {"i": i})
            await s.commit()

        async def drain(worker: str) -> list[uuid.UUID]:
            got = []
            async with maker() as s:
                while (job := await jobqueue.claim(s, worker)) is not None:
                    if job.owner_id == owner:
                        got.append(job.id)
                    await asyncio.sleep(0)
            return got

        results = await asyncio.gather(*(drain(f"w{i}") for i in range(4)))
        claimed = [j for r in results for j in r]
        assert len(claimed) == 10
        assert len(set(claimed)) == 10
    finally:
        async with maker() as s:
            await s.execute(delete(Job).where(Job.owner_id == owner))
            await s.commit()
        await engine.dispose()


async def test_defer_keeps_attempts_and_reschedules(session):
    await _enqueue(session)
    claimed = await jobqueue.claim(session, "w1")
    await jobqueue.defer(session, claimed, 600, "quota", result={"deferrals": 1})
    await session.refresh(claimed)
    assert claimed.status == JobStatus.QUEUED and claimed.attempts == 0
    assert claimed.run_after > datetime.now(UTC) + timedelta(seconds=590)
    assert claimed.result == {"deferrals": 1} and claimed.last_error == "quota"
    assert await jobqueue.claim(session, "w1") is None  # not runnable before run_after
