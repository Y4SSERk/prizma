"""Lesson jobs.

- ``process_course``: parse, chunk and extract concepts from an uploaded PDF, store sections, then
  queue ``generate_formats`` for the Data + Information levels (progressive delivery).
- ``generate_formats``: generate the missing formats of some levels for the course's top 3
  intelligences, section by section, into the shared format cache.
"""

import logging
import time
import uuid
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service import jobqueue
from content_service.annotate import annotate_course
from content_service.inference import InferenceClient
from content_service.models import (
    Chunk,
    Concept,
    ConceptPrereq,
    Course,
    CourseFile,
    CourseStatus,
    Section,
)
from content_service.pipeline.generate import (
    SectionInput,
    build_generation_graph,
    build_sections,
    summarize,
)

log = logging.getLogger(__name__)

JOB_KIND = "process_course"
GENERATE_KIND = "generate_formats"
UPLOAD_LEVELS = ["data", "information"]
PROMPT_CONCEPTS = 20


class RetryLater(Exception):
    """Some formats could not be generated yet (quota or rate window); retry the job later."""

    def __init__(self, seconds: float, result: dict[str, Any]) -> None:
        super().__init__(f"LLM unavailable, retry in {seconds:.0f}s")
        self.seconds = seconds
        self.result = result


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
        await session.execute(delete(Section).where(Section.course_id == course_id))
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
        sections = build_sections(state["chunks"])
        session.add_all(
            Section(
                course_id=course_id,
                ord=sec.ord,
                heading=sec.heading[:300] if sec.heading else None,
                chunk_ords=sec.chunk_ords,
                page_start=sec.page_start,
                page_end=sec.page_end,
                token_estimate=sec.token_estimate,
                text_hash=sec.text_hash,
            )
            for sec in sections
        )
        owner_id = await session.scalar(select(Course.owner_id).where(Course.id == course_id))
        follow_up = jobqueue.enqueue(
            session, GENERATE_KIND, owner_id, {"course_id": str(course_id), "levels": UPLOAD_LEVELS}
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
        "sections": len(sections),
        "generate_job_id": str(follow_up.id),
        "prerequisites": sum(len(c.prerequisites) for c in concepts),
        "concept_source": state["concept_source"],
        "llm": state.get("llm"),
        "timings": {**state["timings"], "total": round(time.perf_counter() - start, 3)},
    }
    log.info("course processed", extra={"course_id": str(course_id), **result})
    return result


async def load_sections(
    session: AsyncSession, course_id: uuid.UUID
) -> tuple[Course, list[SectionInput], list[str]]:
    course = await session.get(Course, course_id)
    if course is None:
        raise LookupError(f"course {course_id} not found")
    rows = list(
        await session.scalars(
            select(Section).where(Section.course_id == course_id).order_by(Section.ord)
        )
    )
    texts = dict(
        (
            await session.execute(select(Chunk.ord, Chunk.text).where(Chunk.course_id == course_id))
        ).all()
    )
    sections = [
        SectionInput(
            ord=r.ord,
            heading=r.heading,
            chunks=[(o, texts[o]) for o in r.chunk_ords if o in texts],
            page_start=r.page_start,
            page_end=r.page_end,
            token_estimate=r.token_estimate,
            text_hash=r.cache_hash,
        )
        for r in rows
    ]
    concepts = list(
        await session.scalars(
            select(Concept.name)
            .where(Concept.course_id == course_id)
            .order_by(Concept.score.desc())
            .limit(PROMPT_CONCEPTS)
        )
    )
    return course, sections, concepts


async def generate_formats(
    sessionmaker: async_sessionmaker[AsyncSession],
    generator: Any,
    course_id: uuid.UUID,
    levels: list[str],
    inference: InferenceClient | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    annotations = await annotate_course(sessionmaker, inference, course_id)
    async with sessionmaker() as session:
        course, sections, concepts = await load_sections(session, course_id)
    if not sections:
        raise LookupError(f"course {course_id} has no sections yet")
    state = await build_generation_graph(generator).ainvoke(
        {
            "sections": sections,
            "intelligences": list(course.top_intelligences),
            "levels": levels,
            "concepts": concepts,
            "results": [],
        }
    )
    results = state["results"]
    summary = {
        "levels": levels,
        "intelligences": list(course.top_intelligences),
        **summarize(results),
        **annotations,
        "seconds": round(time.perf_counter() - start, 2),
    }
    log.info("formats generated", extra={"course_id": str(course_id), **summary})
    waits = [r.retry_after for r in results if r.missing and r.retry_after is not None]
    if summary["missing"]:
        errors = sorted({r.error for r in results if r.error})
        summary["errors"] = errors[:3]
        # Quota or rate window: everything done so far is cached, so the retry is cheap.
        raise RetryLater(max(30.0, min(waits)) if waits else 60.0, summary)
    return summary
