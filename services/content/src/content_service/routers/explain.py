"""Remediation (F20): a concept the learner has not mastered, explained another way.

The lesson used the learner's three strongest formats. This takes the next one, and only the
passages about the concept: a small prompt, and a page about one thing. It is checked and cached
like any other format, so a class pays for it once.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import select

from content_service import jobqueue
from content_service.access import CallerDep, ReadableCourse
from content_service.db import SessionDep
from content_service.models import AdaptedOutput, Concept, CourseStatus, DikwLevel, Job, JobStatus
from content_service.pipeline.generate import PROMPTS, focused_key
from content_service.pipeline.routing import top_intelligences
from content_service.processing import EXPLAIN_KIND, load_passages
from content_service.schemas import ExplanationOut, FormatOut, waits_until

router = APIRouter(tags=["lessons"])

WAYS = 3  # other formats to offer: the 4th to the 6th of the learner
RETRY_FAILED_AFTER = timedelta(minutes=5)


@router.get(
    "/courses/{course_id}/concepts/{concept_id}/explanation",
    response_model=ExplanationOut,
    responses={202: {"model": ExplanationOut, "description": "It is being written"}},
)
async def explain(
    concept_id: uuid.UUID,
    course: ReadableCourse,
    caller: CallerDep,
    session: SessionDep,
    response: Response,
    level: DikwLevel = DikwLevel.DATA,
    way: Annotated[int, Query(ge=0, lt=WAYS, description="0: the next-best format")] = 0,
) -> ExplanationOut:
    concept = await session.get(Concept, concept_id)
    if concept is None or concept.course_id != course.id or course.status != CourseStatus.READY:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Concept not found")
    lesson = caller.intelligences(course)
    ranked = top_intelligences(await caller.scores(course), k=9)
    intelligence = [i for i in ranked if i not in lesson][way]
    out = ExplanationOut(
        status="ready",
        course_id=course.id,
        concept_id=concept.id,
        concept=concept.name,
        level=level,
        intelligence=intelligence,
        ways=WAYS,
    )
    passages = await load_passages(session, course.id, concept)
    key = focused_key(passages, intelligence, level, PROMPTS.version)
    row = await session.get(AdaptedOutput, key)
    if row is not None:
        ords = passages.chunk_ords
        content = {
            **row.content,
            "source_chunks": [ords[i] for i in row.content["source_index"] if i < len(ords)]
            or ords,
        }
        out.format = FormatOut(
            intelligence=intelligence,
            **content,
            faithfulness=row.faithfulness,
            flagged=row.flagged,
            draft=row.draft,
        )
        return out

    response.status_code = status.HTTP_202_ACCEPTED
    out.status = "generating"
    payload = {
        "course_id": str(course.id),
        "concept_id": str(concept.id),
        "level": level.value,
        "intelligence": intelligence,
    }
    job = await session.scalar(
        select(Job)
        .where(Job.kind == EXPLAIN_KIND, Job.payload.contains(payload))
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    if job is not None and job.status == JobStatus.FAILED:
        if job.updated_at > datetime.now(UTC) - RETRY_FAILED_AFTER:
            out.status = "failed"  # do not queue a doomed job on every request
            return out
        job = None
    if job is None or job.status == JobStatus.SUCCEEDED:
        job = jobqueue.enqueue(session, EXPLAIN_KIND, course.owner_id, payload)
        await session.commit()
    out.waits_until = waits_until([job])
    return out
