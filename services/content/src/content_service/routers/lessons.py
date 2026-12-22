"""Lessons: the generated formats of a course, level by level (spec F09).

Data + Information are queued at upload. Asking for a level that is not complete queues its
generation (once) and returns what is ready so far with 202, so the client can show the first
sections while the rest is generated. Knowledge and Wisdom unlock on mastery >= 0.85 from week 5;
until then any owner may request them.
"""

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from content_service import jobqueue
from content_service.cache import format_key
from content_service.db import SessionDep
from content_service.models import AdaptedOutput, Course, CourseStatus, DikwLevel, Job, Section
from content_service.pipeline.generate import LEVELS, PROMPTS
from content_service.processing import GENERATE_KIND
from content_service.routers.courses import owned_course
from content_service.schemas import (
    FormatOut,
    LessonOverview,
    LevelOut,
    LevelProgress,
    SectionLevelOut,
    SectionRef,
)
from prizma_common.auth import CurrentPrincipal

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
        ).where(AdaptedOutput.cache_key.in_(list(wanted)))
    )
    formats = {}
    for key, content, faithfulness, flagged in rows:
        section, intelligence, level = wanted[key]
        formats[section.ord, intelligence, level] = {
            **content,
            "source_chunks": _own_chunks(content, section),
            "faithfulness": faithfulness,
            "flagged": flagged,
        }
    return formats


def _own_chunks(content: dict[str, Any], section: Section) -> list[int]:
    """A cached format may come from another course, where the same text had other chunk numbers:
    positions within the section are what the two have in common."""
    ords = section.chunk_ords
    if "source_index" in content:
        return [ords[i] for i in content["source_index"] if i < len(ords)] or list(ords)
    return [o for o in content["source_chunks"] if o in ords] or list(ords)


async def _active_job(session, course_id: uuid.UUID, level: str) -> Job | None:
    return await session.scalar(
        select(Job)
        .where(
            Job.kind == GENERATE_KIND,
            Job.status.in_(ACTIVE),
            Job.payload.contains({"course_id": str(course_id), "levels": [level]}),
        )
        .order_by(Job.created_at)
        .limit(1)
    )


def _ready(sections, intelligences, level, formats) -> int:
    return sum(all((s.ord, i, level) in formats for i in intelligences) for s in sections)


@router.get("/{course_id}", response_model=LessonOverview)
async def lesson_overview(
    course_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep
) -> LessonOverview:
    course = await owned_course(course_id, principal, session)
    sections = await _sections(session, course_id)
    intel = list(course.top_intelligences)
    formats = await _formats(session, sections, intel, list(LEVELS))
    levels = {}
    for level in LEVELS:
        job = await _active_job(session, course_id, level)
        levels[level] = LevelProgress(
            ready_sections=_ready(sections, intel, level, formats),
            total_sections=len(sections),
            job_id=job.id if job else None,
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
    course_id: uuid.UUID,
    level: DikwLevel,
    principal: CurrentPrincipal,
    session: SessionDep,
    response: Response,
) -> LevelOut:
    course: Course = await owned_course(course_id, principal, session)
    if course.status == CourseStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Course processing failed")
    intel = list(course.top_intelligences)
    sections = await _sections(session, course_id) if course.status == CourseStatus.READY else []
    formats = await _formats(session, sections, intel, [level.value])
    ready = _ready(sections, intel, level.value, formats)

    job_id = None
    if course.status != CourseStatus.READY:
        state = "pending"  # the analysis job queues Data + Information when it finishes
    elif ready == len(sections):
        state = "complete"
    else:
        state = "generating"
        job = await _active_job(session, course_id, level.value)
        if job is None:
            job = jobqueue.enqueue(
                session,
                GENERATE_KIND,
                course.owner_id,
                {"course_id": str(course_id), "levels": [level.value]},
            )
            await session.commit()
        job_id = job.id
    if state != "complete":
        response.status_code = status.HTTP_202_ACCEPTED

    return LevelOut(
        course_id=course.id,
        level=level.value,
        status=state,
        intelligences=intel,
        ready_sections=ready,
        total_sections=len(sections),
        job_id=job_id,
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
