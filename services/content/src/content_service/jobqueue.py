"""Postgres job queue: claim with SELECT ... FOR UPDATE SKIP LOCKED, no broker, no scheduler.

Lifecycle: queued -> running -> succeeded | failed. A failed attempt goes back to queued with an
exponential backoff until max_attempts. A job left running past its lease (worker crashed) is
put back in the queue by ``requeue_stale``.
"""

import uuid
from collections.abc import Collection
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, true, update
from sqlalchemy.ext.asyncio import AsyncSession

from content_service.models import Job, JobStatus

PROCESS_KIND = "process_course"  # one per upload
ERASED = "erased"


def _now() -> datetime:
    return datetime.now(UTC)


def enqueue(
    session: AsyncSession,
    kind: str,
    owner_id: uuid.UUID,
    payload: dict[str, Any],
    max_attempts: int = 3,
) -> Job:
    job = Job(
        id=uuid.uuid4(),
        kind=kind,
        owner_id=owner_id,
        payload=payload,
        status=JobStatus.QUEUED,
        attempts=0,
        max_attempts=max_attempts,
        run_after=_now(),
    )
    session.add(job)
    return job


async def claim(session: AsyncSession, worker_id: str, kind: str | None = None) -> Job | None:
    """Atomically take the oldest runnable job (of one kind); concurrent workers never get the
    same one."""
    candidate = (
        select(Job.id)
        .where(
            Job.status == JobStatus.QUEUED,
            Job.run_after <= _now(),
            true() if kind is None else Job.kind == kind,
        )
        .order_by(Job.run_after, Job.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    job = await session.scalar(
        update(Job)
        .where(Job.id == candidate)
        .values(
            status=JobStatus.RUNNING,
            attempts=Job.attempts + 1,
            locked_at=_now(),
            locked_by=worker_id,
        )
        .returning(Job)
    )
    await session.commit()
    return job


async def renew(session: AsyncSession, job_ids: Collection[uuid.UUID]) -> set[uuid.UUID]:
    """Extend the lease of running jobs: waiting for an LLM rate window can take minutes. Returns
    those that still exist; the others went with their course."""
    alive = await session.scalars(
        update(Job)
        .where(Job.id.in_(job_ids), Job.status == JobStatus.RUNNING)
        .values(locked_at=_now())
        .returning(Job.id)
    )
    found = set(alive)
    await session.commit()
    return found


async def complete(session: AsyncSession, job_id: uuid.UUID, result: dict[str, Any]) -> None:
    await session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.RUNNING)  # not when erased meanwhile
        .values(
            status=JobStatus.SUCCEEDED,
            result=result,
            finished_at=_now(),
            locked_at=None,
            last_error=None,
        )
    )
    await session.commit()


async def fail(session: AsyncSession, job: Job, error: str, *, retryable: bool = True) -> bool:
    """Record a failed attempt. Returns True when the job will be retried."""
    retry = retryable and job.attempts < job.max_attempts
    values: dict[str, Any] = {"last_error": error[:2000], "locked_at": None, "locked_by": None}
    if retry:
        backoff = timedelta(seconds=5 * 2 ** (job.attempts - 1))
        values |= {"status": JobStatus.QUEUED, "run_after": _now() + backoff}
    else:
        values |= {"status": JobStatus.FAILED, "finished_at": _now()}
    await session.execute(
        update(Job).where(Job.id == job.id, Job.status == JobStatus.RUNNING).values(**values)
    )
    await session.commit()
    return retry


async def defer(
    session: AsyncSession,
    job: Job,
    seconds: float,
    reason: str,
    result: dict[str, Any] | None = None,
) -> None:
    """Put a job back for later without spending an attempt (e.g. the LLM quota is used up)."""
    await session.execute(
        update(Job)
        .where(Job.id == job.id, Job.status == JobStatus.RUNNING)
        .values(
            status=JobStatus.QUEUED,
            attempts=Job.attempts - 1,
            run_after=_now() + timedelta(seconds=seconds),
            last_error=reason[:2000],
            result=result,
            locked_at=None,
            locked_by=None,
        )
    )
    await session.commit()


async def requeue_stale(session: AsyncSession, lease_seconds: int) -> int:
    """Put back jobs whose worker died mid-run; fail them if they are out of attempts."""
    cutoff = _now() - timedelta(seconds=lease_seconds)
    stale = Job.status == JobStatus.RUNNING
    requeued = await session.execute(
        update(Job)
        .where(stale, Job.locked_at < cutoff, Job.attempts < Job.max_attempts)
        .values(status=JobStatus.QUEUED, locked_at=None, locked_by=None, run_after=_now())
    )
    await session.execute(
        update(Job)
        .where(stale, Job.locked_at < cutoff, Job.attempts >= Job.max_attempts)
        .values(
            status=JobStatus.FAILED,
            locked_at=None,
            last_error="lease expired (worker stopped)",
            finished_at=_now(),
        )
    )
    await session.commit()
    return requeued.rowcount or 0
