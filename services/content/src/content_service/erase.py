"""Erase courses and every cached text made only from them (spec section 3, privacy)."""

import uuid
from collections.abc import Sequence

from sqlalchemy import ColumnElement, delete, exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from content_service.jobqueue import ERASED, PROCESS_KIND
from content_service.models import AdaptedOutput, Course, Job, JobStatus, LLMCacheEntry, Section


async def erase_courses(session: AsyncSession, where: ColumnElement[bool]) -> int:
    ids = list(await session.scalars(select(Course.id).where(where)))
    if not ids:
        return 0
    rows = await session.execute(
        select(Section.text_hash, Section.reuse_hash).where(Section.course_id.in_(ids))
    )
    hashes = {h for row in rows for h in row if h}
    jobs = Job.payload["course_id"].astext.in_([str(i) for i in ids])
    await session.execute(delete(Job).where(jobs, Job.kind != PROCESS_KIND))
    # That a file was uploaded counts for the daily limit, or deleting would give it back. The row
    # says nothing about the file, and goes with the account.
    await session.execute(
        update(Job).where(jobs).values(status=JobStatus.FAILED, last_error=ERASED, result=None)
    )
    await session.execute(delete(Course).where(Course.id.in_(ids)))  # cascades to the rest
    await _erase_formats(session, list(hashes))
    return len(ids)


async def _erase_formats(session: AsyncSession, hashes: Sequence[str]) -> None:
    """Formats are shared by text: keep those another course still uses."""
    in_use = exists().where(
        or_(
            Section.text_hash == AdaptedOutput.text_hash,
            Section.reuse_hash == AdaptedOutput.text_hash,
        )
    )
    await session.execute(delete(AdaptedOutput).where(AdaptedOutput.text_hash.in_(hashes), ~in_use))


async def erase_leftovers(session: AsyncSession, owner_id: uuid.UUID | None) -> None:
    """What a job stored after its course was erased: texts no section uses any more."""
    used = select(Section.id).where(
        or_(
            Section.text_hash == AdaptedOutput.text_hash,
            Section.reuse_hash == AdaptedOutput.text_hash,
        )
    )
    await session.execute(delete(AdaptedOutput).where(~used.exists()))
    if owner_id is None:
        return
    if await session.scalar(select(Course.id).where(Course.owner_id == owner_id).limit(1)) is None:
        await session.execute(delete(LLMCacheEntry).where(LLMCacheEntry.owner_id == owner_id))


async def erase_owner(session: AsyncSession, owner_id: uuid.UUID) -> int:
    erased = await erase_courses(session, Course.owner_id == owner_id)
    await session.execute(delete(Job).where(Job.owner_id == owner_id))
    await session.execute(delete(LLMCacheEntry).where(LLMCacheEntry.owner_id == owner_id))
    return erased
