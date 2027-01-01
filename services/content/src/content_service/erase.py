"""Erase courses and every cached text made only from them (spec section 3, privacy)."""

import uuid
from collections.abc import Sequence

from sqlalchemy import ColumnElement, delete, exists, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from content_service.models import AdaptedOutput, Course, Job, LLMCacheEntry, Section


async def erase_courses(session: AsyncSession, where: ColumnElement[bool]) -> int:
    ids = list(await session.scalars(select(Course.id).where(where)))
    if not ids:
        return 0
    rows = await session.execute(
        select(Section.text_hash, Section.reuse_hash).where(Section.course_id.in_(ids))
    )
    hashes = {h for row in rows for h in row if h}
    await session.execute(
        delete(Job).where(Job.payload["course_id"].astext.in_([str(i) for i in ids]))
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


async def erase_owner(session: AsyncSession, owner_id: uuid.UUID) -> int:
    erased = await erase_courses(session, Course.owner_id == owner_id)
    await session.execute(delete(Job).where(Job.owner_id == owner_id))
    await session.execute(delete(LLMCacheEntry).where(LLMCacheEntry.owner_id == owner_id))
    return erased
