"""Lesson jobs.

- ``process_course``: parse, chunk and extract concepts from an uploaded PDF, store sections, then
  queue ``generate_formats`` for the Data + Information levels (progressive delivery).
- ``generate_quiz``: the multiple-choice quiz of one level.
- ``generate_formats``: generate the missing formats of some levels and sections for the course's
  top 3 intelligences into the shared format cache. Sections are written as the learner reads:
  the first ones at upload, the next ones shortly before they are needed.
"""

import logging
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service import files, jobqueue, metrics
from content_service.annotate import annotate_course
from content_service.cache import Cache
from content_service.changes import announce
from content_service.inference import InferenceClient, InferenceUnavailable
from content_service.models import (
    Chunk,
    Concept,
    ConceptPrereq,
    Course,
    CourseFile,
    CourseStatus,
    Quiz,
    QuizQuestion,
    Section,
)
from content_service.pipeline.draft import QUIZ_CONCEPTS, worth_it
from content_service.pipeline.generate import (
    SectionInput,
    SectionResult,
    build_generation_graph,
    build_sections,
    summarize,
)
from content_service.pipeline.llm import LLMClient, LLMUnavailable
from content_service.pipeline.quiz import (
    CONCEPTS,
    FACTUAL_LEVELS,
    QuizConcept,
    generate_quiz,
    simple_quiz,
)
from content_service.pipeline.routing import top_intelligences

log = logging.getLogger(__name__)

JOB_KIND = jobqueue.PROCESS_KIND
GENERATE_KIND = "generate_formats"
QUIZ_KIND = "generate_quiz"
EXPLAIN_KIND = "explain_concept"
MAX_PASSAGES = 3  # of the PDF, given to explain one concept
QUIZ_PASSAGES = 5  # that name a concept, for the local model's quiz
UPLOAD_LEVELS = ["data", "information"]
PROMPT_CONCEPTS = 20
MAX_SEEN = 36  # earlier questions an exam must not repeat: three quizzes of twelve
READ_AHEAD = 2  # sections written beyond the one being read


def generate_payload(
    course_id: uuid.UUID,
    levels: list[str],
    sections: list[int],
    reading: int,
    intelligences: list[str],
    concepts: Sequence[str] = (),
) -> dict[str, Any]:
    """Data and Information always go together: one call then reads the section once for both.
    ``concepts``: key phrases to go by while the course's concepts are still being chosen."""
    if set(levels) & set(UPLOAD_LEVELS):
        levels = UPLOAD_LEVELS
    return {
        "course_id": str(course_id),
        "levels": list(levels),
        "sections": sections,
        "reading": reading,  # the section someone is waiting for
        "intelligences": intelligences,
        "concepts": list(concepts),
    }


class RetryLater(Exception):
    """Some formats could not be generated yet (quota or rate window); retry the job later."""

    def __init__(self, seconds: float, result: dict[str, Any]) -> None:
        super().__init__(f"LLM unavailable, retry in {seconds:.0f}s")
        self.seconds = seconds
        self.result = result


def split_by_group(course: Course) -> list[list[str]]:
    """The formats to write for each group, without those an earlier group already gets."""
    seen: set[str] = set()
    parts = []
    for wanted in [top_intelligences(g) for g in course.groups] or [course.top_intelligences]:
        if new := [i for i in wanted if i not in seen]:
            parts.append(new)
            seen.update(new)
    return parts


async def set_course_status(
    session: AsyncSession, course_id: uuid.UUID, status: str, error: str | None = None
) -> None:
    await session.execute(
        update(Course).where(Course.id == course_id).values(status=status, error=error)
    )
    await announce(session, course_id)
    await session.commit()


async def process_course(
    sessionmaker: async_sessionmaker[AsyncSession],
    graph: Any,
    course_id: uuid.UUID,
    max_pages: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    async with sessionmaker() as session:
        data = await files.load(session, course_id)
        if data is None:
            raise LookupError(f"course {course_id} has no file")
        await set_course_status(session, course_id, CourseStatus.PROCESSING)

    # The first lesson needs the text only, so it is written while the LLM chooses the concepts.
    given = {"pdf": data, "max_pages": max_pages, "timings": {}}
    async for state in graph.astream(given, stream_mode="values"):
        if "candidates" in state and "concepts" not in state:
            sections, generate_job_id = await _store_text(sessionmaker, course_id, state)
    await _store_concepts(sessionmaker, course_id, state)

    concepts = state["concepts"]
    result = {
        "pages": len(state["pages"]),
        "scanned_pages": sum(p.scanned for p in state["pages"]),
        "chunks": len(state["chunks"]),
        "concepts": len(concepts),
        "sections": sections,
        "generate_job_id": str(generate_job_id),
        "prerequisites": sum(len(c.prerequisites) for c in concepts),
        "concept_source": state["concept_source"],
        "llm": state.get("llm"),
        "timings": {**state["timings"], "total": round(time.perf_counter() - start, 3)},
    }
    metrics.count_tokens("concepts", state.get("llm"))
    log.info("course processed", extra={"course_id": str(course_id), **result})
    return result


async def _store_text(
    sessionmaker: async_sessionmaker[AsyncSession], course_id: uuid.UUID, state: dict[str, Any]
) -> tuple[int, uuid.UUID]:
    """Passages, sections and the jobs that write the first lessons. The course opens here."""
    sections = build_sections(state["chunks"])
    phrases = [c.name for c in state["candidates"][:PROMPT_CONCEPTS]]
    async with sessionmaker() as session, session.begin():
        # Idempotent on retry: replace whatever a previous attempt stored.
        for table in (Chunk, Quiz, Concept, Section):
            await session.execute(delete(table).where(table.course_id == course_id))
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
        course = await session.get_one(Course, course_id)
        owner_id = course.owner_id
        course.status, course.error = CourseStatus.READY, None
        course.page_count, course.concept_source = len(state["pages"]), None
        await announce(session, course_id)
        first = [s.ord for s in sections[: READ_AHEAD + 1]]
        # One job per class group, the largest first; a format two groups share is written once.
        follow_ups = [
            jobqueue.enqueue(
                session,
                GENERATE_KIND,
                owner_id,
                generate_payload(course_id, UPLOAD_LEVELS, first, 0, intelligences, phrases),
            )
            for intelligences in split_by_group(course)
        ]
    return len(sections), follow_ups[0].id


async def _store_concepts(
    sessionmaker: async_sessionmaker[AsyncSession], course_id: uuid.UUID, state: dict[str, Any]
) -> None:
    """The concepts and the first quiz. The PDF is no longer needed."""
    concepts = state["concepts"]
    async with sessionmaker() as session, session.begin():
        owner_id = await session.scalar(select(Course.owner_id).where(Course.id == course_id))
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
        if concepts:  # the first quiz is ready by the time the first formats are read
            jobqueue.enqueue(
                session, QUIZ_KIND, owner_id, {"course_id": str(course_id), "level": "data"}
            )
        await session.execute(
            update(Course)
            .where(Course.id == course_id)
            .values(concept_source=state["concept_source"])
        )
        # Everything is taken out of the PDF now: it would only fill the disk.
        await session.execute(delete(CourseFile).where(CourseFile.course_id == course_id))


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


async def load_passages(
    session: AsyncSession, course_id: uuid.UUID, concept: Concept
) -> SectionInput:
    """The section that introduces a concept, cut down to the passages that speak of it."""
    _, sections, _ = await load_sections(session, course_id)
    home = next((s for s in sections if concept.first_chunk_ord in s.chunk_ords), sections[0])
    name = concept.name.casefold()
    speaking = [
        (o, text)
        for o, text in home.chunks
        if o == concept.first_chunk_ord or name in text.casefold()
    ]
    return replace(home, chunks=(speaking or home.chunks)[:MAX_PASSAGES], focus=concept.name)


async def explain_concept(
    sessionmaker: async_sessionmaker[AsyncSession],
    generator: Any,
    course_id: uuid.UUID,
    concept_id: uuid.UUID,
    level: str,
    intelligence: str,
) -> dict[str, Any]:
    """One concept in one more format (F20). Written at once: a learner is waiting for it."""
    async with sessionmaker() as session:
        concept = await session.get(Concept, concept_id)
        if concept is None:
            raise LookupError(f"concept {concept_id} not found")
        passages = await load_passages(session, course_id, concept)
    result = await generator.ensure_section(
        replace(passages, urgent=True), [intelligence], [level], [concept.name]
    )
    summary = summarize([result])
    metrics.count_formats({"levels": [level], "intelligences": [intelligence], **summary})
    log.info("concept explained", extra={"course_id": str(course_id), **summary})
    if result.missing:
        raise RetryLater(max(30.0, result.retry_after or 60.0), summary)
    return summary


async def generate_formats(
    sessionmaker: async_sessionmaker[AsyncSession],
    generator: Any,
    course_id: uuid.UUID,
    levels: list[str],
    inference: InferenceClient | None = None,
    wanted: list[int] | None = None,
    reading: int | None = None,
    intelligences: list[str] | None = None,
    phrases: Sequence[str] = (),
) -> dict[str, Any]:
    """``wanted``: section numbers (default: all). ``reading``: the one a learner waits for; it is
    embedded and written before anything is done for the others."""
    start = time.perf_counter()
    async with sessionmaker() as session:
        course, sections, _ = await load_sections(session, course_id)
    if not sections:
        raise LookupError(f"course {course_id} has no sections yet")
    formats = intelligences or list(course.top_intelligences)
    todo = [s for s in sections if wanted is None or s.ord in wanted]
    urgent = [s for s in todo if s.ord == reading]
    graph = build_generation_graph(generator)
    results: list[SectionResult] = []
    annotations: Counter[str] = Counter()
    problems: dict[str, str] = {}
    for batch in (urgent, [s for s in todo if s.ord != reading]):
        if not batch:
            continue
        ords = [o for s in batch for o in s.chunk_ords]
        for key, value in (await annotate_course(sessionmaker, inference, course_id, ords)).items():
            if isinstance(value, int):
                annotations[key] += value
            else:
                problems[key] = value
        async with sessionmaker() as session:  # again: a near duplicate may have been found
            _, current, concepts = await load_sections(session, course_id)
        names = {s.ord for s in batch}
        state = await graph.ainvoke(
            {
                "sections": [
                    replace(s, urgent=s.ord == reading) for s in current if s.ord in names
                ],
                "intelligences": formats,
                "levels": levels,
                "concepts": concepts or list(phrases),
                "results": [],
            }
        )
        results += state["results"]
        opened = next((r for r in state["results"] if r.section_ord == 0), None)
        if "data" in levels and opened and opened.generated and not opened.missing:
            waited = datetime.now(UTC) - course.created_at
            metrics.FIRST_CONTENT.observe(waited.total_seconds())
    summary = {
        "levels": levels,
        "intelligences": formats,
        **summarize(results),
        **annotations,
        **problems,
        "seconds": round(time.perf_counter() - start, 2),
    }
    metrics.count_formats(summary)
    log.info("formats generated", extra={"course_id": str(course_id), **summary})
    waits = [r.retry_after for r in results if r.missing and r.retry_after is not None]
    if summary["missing"]:
        errors = sorted({r.error for r in results if r.error})
        summary["errors"] = errors[:3]
        # Quota or rate window: everything done so far is cached, so the retry is cheap.
        raise RetryLater(max(30.0, min(waits)) if waits else 60.0, summary)
    return summary


async def load_quiz_concepts(session: AsyncSession, course_id: uuid.UUID) -> list[QuizConcept]:
    """The course's main concepts, each with the passage that introduces it."""
    concepts = list(
        await session.scalars(
            select(Concept)
            .where(Concept.course_id == course_id)
            .order_by(Concept.score.desc(), Concept.first_chunk_ord)
            .limit(CONCEPTS)
        )
    )
    wanted = {o for c in concepts for o in (c.first_chunk_ord, c.first_chunk_ord + 1)}
    texts = dict(
        (
            await session.execute(
                select(Chunk.ord, Chunk.text).where(
                    Chunk.course_id == course_id, Chunk.ord.in_(wanted)
                )
            )
        ).all()
    )
    return [
        QuizConcept(
            id=c.id,
            name=c.name,
            definition=c.definition,
            # The next chunk too: an introduction alone rarely holds three facts.
            passage=f"{texts.get(c.first_chunk_ord, '')}\n{texts.get(c.first_chunk_ord + 1, '')}",
            page=c.first_page,
        )
        for c in concepts
    ]


async def load_simple_concepts(session: AsyncSession, course_id: uuid.UUID) -> list[QuizConcept]:
    """For the local model's quiz: more concepts, as some will not get a usable meaning, and every
    passage that names them, as the one that explains them is not always the first."""
    concepts = list(
        await session.scalars(
            select(Concept)
            .where(Concept.course_id == course_id)
            .order_by(Concept.score.desc(), Concept.first_chunk_ord)
            .limit(QUIZ_CONCEPTS)
        )
    )
    found = []
    for c in concepts:
        named = select(Chunk.text).where(
            Chunk.course_id == course_id, Chunk.text.icontains(c.name, autoescape=True)
        )
        texts = list(await session.scalars(named.order_by(Chunk.ord).limit(QUIZ_PASSAGES)))
        if texts:
            found.append(QuizConcept(c.id, c.name, c.definition, "\n".join(texts), c.first_page))
    return found


async def process_quiz(
    sessionmaker: async_sessionmaker[AsyncSession],
    llm: LLMClient | None,
    cache: Cache,
    course_id: uuid.UUID,
    level: str,
    inference: InferenceClient | None = None,
    exam_id: uuid.UUID | None = None,
    drafts: bool = False,
) -> dict[str, Any]:
    """The practice quiz of a level, or with ``exam_id`` questions nobody has seen yet.

    An exam needs the practice quiz first: written later, it could ask the same questions, and it
    shows the answers. Anyone with the same PDF gets the same practice quiz from the cache.
    """
    if exam_id is not None:
        await process_quiz(sessionmaker, llm, cache, course_id, level, inference, drafts=drafts)
    start = time.perf_counter()
    async with sessionmaker() as session:
        exists = await session.scalar(
            select(Quiz.id).where(
                Quiz.course_id == course_id,
                Quiz.dikw_level == level,
                Quiz.exam_id.is_(None) if exam_id is None else Quiz.exam_id == exam_id,
            )
        )
        concepts = await load_quiz_concepts(session, course_id)
        source = await session.scalar(select(Course.concept_source).where(Course.id == course_id))
        seen = list(
            await session.scalars(
                select(QuizQuestion.stem)
                .join(Quiz, Quiz.id == QuizQuestion.quiz_id)
                .where(Quiz.course_id == course_id, Quiz.dikw_level == level)
                .order_by(Quiz.created_at.desc(), QuizQuestion.ord)
                .limit(MAX_SEEN)
            )
        )
    if exists is not None:
        return {"quiz_id": str(exists), "level": level, "already_there": True}
    if not concepts:
        if source is None:
            raise RetryLater(10, {"error": "the concepts are still being chosen"})
        raise LookupError(f"course {course_id} has no concepts to ask about")
    try:
        made = await generate_quiz(
            llm, cache, level, concepts, inference, avoid=seen if exam_id else ()
        )
    except LLMUnavailable as exc:
        later = RetryLater(max(30.0, exc.retry_after or 60.0), {"error": str(exc)[:300]})
        # A simple quiz tests facts only: Knowledge, Wisdom and exams wait for the real one.
        simple = drafts and exam_id is None and level in FACTUAL_LEVELS
        if llm is None or not simple or not worth_it(exc.retry_after):
            raise later from exc
        async with sessionmaker() as session:
            rows = await session.execute(
                select(Concept.name, Concept.definition)
                .where(Concept.course_id == course_id)
                .order_by(Concept.score.desc())
                .limit(20)
            )
            others = [(name, definition) for name, definition in rows]
            concepts = await load_simple_concepts(session, course_id)
        try:
            made = await simple_quiz(llm, concepts, others, inference)
        except (LLMUnavailable, InferenceUnavailable) as failed:
            log.warning("no simple quiz", extra={"error": str(failed)[:300]})
            raise later from exc
    async with sessionmaker() as session, session.begin():
        quiz = Quiz(
            id=uuid.uuid4(),
            course_id=course_id,
            dikw_level=level,
            exam_id=exam_id,
            model=made.model,
        )
        session.add(quiz)
        await session.flush()
        session.add_all(
            QuizQuestion(
                quiz_id=quiz.id,
                ord=i,
                concept_id=concepts[q.concept].id,
                stem=q.stem,
                options=list(q.options),
                correct=q.correct,
                explanation=q.explanation,
                page=concepts[q.concept].page,
            )
            for i, q in enumerate(made.questions)
        )
    metrics.count_tokens("quiz", made.call)
    return {
        "quiz_id": str(quiz.id),
        "level": level,
        "questions": len(made.questions),
        "dropped": made.dropped,
        "cache_hit": made.call is None,
        "llm": made.call,
        "seconds": round(time.perf_counter() - start, 2),
    }
