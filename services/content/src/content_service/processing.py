"""The ``process_course`` job: run the pipeline on an uploaded PDF and store the results."""

import logging
import time
import uuid
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service.models import (
    Chunk,
    Concept,
    ConceptPrereq,
    Course,
    CourseFile,
    CourseStatus,
)

log = logging.getLogger(__name__)

JOB_KIND = "process_course"


async def set_course_status(
    session: AsyncSession, course_id: uuid.UUID, status: str, error: str | None = None
) -> None:
    await session.execute(
        update(Course).where(Course.id == course_id).values(status=status, error=error)
    )
    await session.commit()


async def process_course(
    sessionmaker: async_sessionmaker[AsyncSession],
    graph: Any,
    course_id: uuid.UUID,
    max_pages: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    async with sessionmaker() as session:
        data = await session.scalar(
            select(CourseFile.data).where(CourseFile.course_id == course_id)
        )
        if data is None:
            raise LookupError(f"course {course_id} has no file")
        await set_course_status(session, course_id, CourseStatus.PROCESSING)

    state = await graph.ainvoke({"pdf": data, "max_pages": max_pages, "timings": {}})
    concepts = state["concepts"]

    async with sessionmaker() as session, session.begin():
        # Idempotent on retry: replace whatever a previous attempt stored.
        await session.execute(delete(Chunk).where(Chunk.course_id == course_id))
        await session.execute(delete(Concept).where(Concept.course_id == course_id))
        session.add_all(
            Chunk(
                course_id=course_id,
                ord=c.ord,
                heading=c.heading[:300] if c.heading else None,
                text=c.text,
                page_start=c.page_start,
                page_end=c.page_end,
                token_estimate=c.token_estimate,
                chunk_hash=c.chunk_hash,
            )
            for c in state["chunks"]
        )
        ids = {c.key: uuid.uuid4() for c in concepts}
        session.add_all(
            Concept(
                id=ids[c.key],
                course_id=course_id,
                name=c.name,
                normalized_name=c.key[:200],
                definition=c.definition,
                first_chunk_ord=c.first_ord,
                first_page=c.first_page,
                score=c.score,
            )
            for c in concepts
        )
        await session.flush()
        session.add_all(
            ConceptPrereq(concept_id=ids[c.key], prerequisite_id=ids[p])
            for c in concepts
            for p in c.prerequisites
            if p in ids
        )
        await session.execute(
            update(Course)
            .where(Course.id == course_id)
            .values(
                status=CourseStatus.READY,
                page_count=len(state["pages"]),
                concept_source=state["concept_source"],
                error=None,
            )
        )

    result = {
        "pages": len(state["pages"]),
        "chunks": len(state["chunks"]),
        "concepts": len(concepts),
        "prerequisites": sum(len(c.prerequisites) for c in concepts),
        "concept_source": state["concept_source"],
        "llm": state.get("llm"),
        "timings": {**state["timings"], "total": round(time.perf_counter() - start, 3)},
    }
    log.info("course processed", extra={"course_id": str(course_id), **result})
    return result
