"""Lessons: the generated formats of a course, level by level (spec F09).

Sections are written as they are read: the first three at upload, then the section asked for and
the two after it. Asking for one that is missing queues it (once) and returns what is ready so far
with 202; 200 means everything around the section asked for is ready. Every level can be read at any
time, and is written when it is first opened; the quizzes stay closed until the levels before them
are mastered (access.py).
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import select

from content_service import jobqueue
from content_service.access import CallerDep, ReadableCourse
from content_service.cache import format_key
from content_service.db import SessionDep
from content_service.models import AdaptedOutput, Course, CourseStatus, DikwLevel, Job, Section
from content_service.pipeline.generate import LEVELS, PROMPTS
from content_service.processing import GENERATE_KIND, READ_AHEAD, generate_payload
from content_service.schemas import (
    FormatOut,
    LessonOverview,
    LevelOut,
    LevelProgress,
    SectionLevelOut,
    SectionRef,
    waits_until,
)

router = APIRouter(prefix="/lessons", tags=["lessons"])

ACTIVE = ("queued", "running")


async def _sections(session, course_id: uuid.UUID) -> list[Section]:
    return list(
        await session.scalars(
            select(Section).where(Section.course_id == course_id).order_by(Section.ord)
        )
    )


async def _formats(
    session, sections: list[Section], intelligences: list[str], levels: list[str]
) -> dict[tuple[int, str, str], dict[str, Any]]:
    """(section ord, intelligence, level) -> cached content, for the current prompt version."""
    wanted = {
        format_key(s.cache_hash, i, lv, PROMPTS.version): (s, i, lv)
        for s in sections
        for i in intelligences
        for lv in levels
    }
    if not wanted:
        return {}
    rows = await session.execute(
        select(
            AdaptedOutput.cache_key,
            AdaptedOutput.content,
            AdaptedOutput.faithfulness,
            AdaptedOutput.flagged,
            AdaptedOutput.draft,
        ).where(AdaptedOutput.cache_key.in_(list(wanted)))
    )
    formats = {}
    for key, content, faithfulness, flagged, draft in rows:
        section, intelligence, level = wanted[key]
        formats[section.ord, intelligence, level] = {
            **content,
            "source_chunks": _own_chunks(content, section),
            "faithfulness": faithfulness,
            "flagged": flagged,
            "draft": draft,
        }
    return formats


def _own_chunks(content: dict[str, Any], section: Section) -> list[int]:
    """A cached format may come from another course, where the same text had other chunk numbers:
    positions within the section are what the two have in common."""
    ords = section.chunk_ords
    if "source_index" in content:
        return [ords[i] for i in content["source_index"] if i < len(ords)] or list(ords)
    return [o for o in content["source_chunks"] if o in ords] or list(ords)


async def _active_jobs(session, course_id: uuid.UUID, level: str) -> list[Job]:
    return list(
        await session.scalars(
            select(Job)
            .where(
                Job.kind == GENERATE_KIND,
                Job.status.in_(ACTIVE),
                Job.payload.contains({"course_id": str(course_id), "levels": [level]}),
            )
            .order_by(Job.created_at)
        )
    )


def _writes(job: Job, course: Course) -> set[str]:
    return set(job.payload.get("intelligences") or course.top_intelligences)


def _covers(job: Job, ord_: int) -> bool:
    sections = job.payload.get("sections")
    return sections is None or ord_ in sections


def _drafts(section: Section, intelligences, level, formats) -> set[str]:
    """What a hosted model still has to write again."""
    made = {i: formats.get((section.ord, i, level)) for i in intelligences}
    return {i for i, f in made.items() if f and f["draft"]}


def _ready(sections, intelligences, level, formats) -> int:
    return sum(all((s.ord, i, level) in formats for i in intelligences) for s in sections)


@router.get("/{course_id}", response_model=LessonOverview)
async def lesson_overview(
    course: ReadableCourse, caller: CallerDep, session: SessionDep
) -> LessonOverview:
    course_id = course.id
    sections = await _sections(session, course_id)
    intel = caller.intelligences(course)
    formats = await _formats(session, sections, intel, list(LEVELS))
    levels = {}
    for level in LEVELS:
        jobs = await _active_jobs(session, course_id, level)
        levels[level] = LevelProgress(
            ready_sections=_ready(sections, intel, level, formats),
            total_sections=len(sections),
            job_id=jobs[0].id if jobs else None,
        )
    return LessonOverview(
        course_id=course.id,
        title=course.title,
        status=course.status,
        intelligences=intel,
        sections=[SectionRef.model_validate(s, from_attributes=True) for s in sections],
        levels=levels,
    )


@router.get(
    "/{course_id}/levels/{level}",
    response_model=LevelOut,
    responses={202: {"model": LevelOut, "description": "Partial: generation in progress"}},
)
async def lesson_level(
    level: DikwLevel,
    course: ReadableCourse,
    caller: CallerDep,
    session: SessionDep,
    response: Response,
    section: Annotated[int, Query(ge=0, description="the section being read")] = 0,
    group: Annotated[
        int | None, Query(ge=0, le=2, description="teacher only: read as this group does")
    ] = None,
) -> LevelOut:
    course_id = course.id
    if course.status == CourseStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Course processing failed")
    intel = caller.intelligences(course, group)
    sections = await _sections(session, course_id) if course.status == CourseStatus.READY else []
    formats = await _formats(session, sections, intel, [level.value])
    ready = _ready(sections, intel, level.value, formats)

    jobs: list[Job] = []
    if course.status != CourseStatus.READY:
        state = "pending"  # the analysis job queues Data + Information when it finishes
    else:
        near = [s for s in sections if section <= s.ord <= section + READ_AHEAD]
        missing = [s.ord for s in near if not _ready([s], intel, level.value, formats)]
        drafts = {s.ord: _drafts(s, intel, level.value, formats) for s in near}
        todo = [s.ord for s in near if s.ord in missing or drafts[s.ord]]
        state = "generating" if missing else "complete" if ready == len(sections) else "ready"
        active = await _active_jobs(session, course_id, level.value) if todo else []
        # Another group's job matters only when it writes something this reader gets too.
        jobs = [j for j in active if _writes(j, course) & set(intel)]
        lacking = {
            o: {i for i in intel if (o, i, level.value) not in formats or i in drafts[o]}
            - {i for j in jobs if _covers(j, o) for i in _writes(j, course)}
            for o in todo
        }
        if new := [o for o in todo if lacking[o]]:
            wanted = [i for i in intel if any(i in lacking[o] for o in new)]
            payload = generate_payload(course_id, [level.value], new, section, wanted)
            jobs.append(jobqueue.enqueue(session, GENERATE_KIND, course.owner_id, payload))
            await session.commit()
    if state in ("pending", "generating"):
        response.status_code = status.HTTP_202_ACCEPTED

    return LevelOut(
        course_id=course.id,
        level=level.value,
        status=state,
        intelligences=intel,
        ready_sections=ready,
        total_sections=len(sections),
        job_ids=[j.id for j in jobs],
        waits_until=waits_until(jobs) if state == "generating" else None,
        sections=[
            SectionLevelOut(
                ord=s.ord,
                heading=s.heading,
                page_start=s.page_start,
                page_end=s.page_end,
                formats=[
                    FormatOut(intelligence=i, **formats[(s.ord, i, level.value)])
                    for i in intel
                    if (s.ord, i, level.value) in formats
                ],
            )
            for s in sections
        ],
    )
