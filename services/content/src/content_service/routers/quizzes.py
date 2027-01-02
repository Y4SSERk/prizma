"""Quizzes (F11): the learner sees questions; only core-service sees the answers."""

import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from content_service import jobqueue
from content_service.access import CallerDep, ReadableCourse
from content_service.db import SessionDep
from content_service.erase import erase_owner
from content_service.models import (
    Concept,
    Course,
    CourseStatus,
    DikwLevel,
    Job,
    JobStatus,
    Quiz,
    QuizQuestion,
)
from content_service.processing import QUIZ_KIND
from content_service.schemas import QuestionOut, QuizKey, QuizOut, QuizQuestionKey, waits_until
from prizma_common.apikeys import require_key

router = APIRouter(tags=["quizzes"])
# For other services only; Caddy does not route /internal.
internal_router = APIRouter(prefix="/internal", tags=["internal"])

RETRY_FAILED_AFTER = timedelta(minutes=5)


async def _questions(session: AsyncSession, quiz_id: uuid.UUID):
    return (
        await session.execute(
            select(QuizQuestion, Concept.name)
            .join(Concept, Concept.id == QuizQuestion.concept_id)
            .where(QuizQuestion.quiz_id == quiz_id)
            .order_by(QuizQuestion.ord)
        )
    ).all()


async def _last_job(session: AsyncSession, course_id: uuid.UUID, level: str) -> Job | None:
    return await session.scalar(
        select(Job)
        .where(
            Job.kind == QUIZ_KIND,
            Job.payload.contains({"course_id": str(course_id), "level": level}),
            ~Job.payload.has_key("exam_id"),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )


@router.get(
    "/courses/{course_id}/quizzes/{level}",
    response_model=QuizOut,
    responses={202: {"model": QuizOut, "description": "The quiz is being written"}},
)
async def get_quiz(
    level: DikwLevel,
    course: ReadableCourse,
    caller: CallerDep,
    session: SessionDep,
    response: Response,
) -> QuizOut:
    if course.status == CourseStatus.FAILED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Course processing failed")
    await caller.check_quiz(course, level)
    out = QuizOut(status="ready", course_id=course.id, level=level)
    quiz = await session.scalar(
        select(Quiz).where(
            Quiz.course_id == course.id, Quiz.dikw_level == level, Quiz.exam_id.is_(None)
        )
    )
    if quiz is not None:
        out.quiz_id = quiz.id
        out.questions = [
            QuestionOut(
                id=q.id, concept_id=q.concept_id, concept=name, stem=q.stem, options=q.options
            )
            for q, name in await _questions(session, quiz.id)
        ]
        return out
    response.status_code = status.HTTP_202_ACCEPTED
    out.status = "generating"
    if course.status != CourseStatus.READY:
        return out
    job = await _last_job(session, course.id, level)
    if job is not None and job.status == JobStatus.FAILED:
        if job.updated_at > datetime.now(UTC) - RETRY_FAILED_AFTER:
            out.status = "failed"  # do not queue a doomed job on every poll
            return out
        job = None
    if job is None or job.status == JobStatus.SUCCEEDED:
        job = jobqueue.enqueue(
            session, QUIZ_KIND, course.owner_id, {"course_id": str(course.id), "level": level}
        )
        await session.commit()
    out.job_id = job.id
    out.waits_until = waits_until([job])
    return out


@internal_router.get(
    "/quizzes/{quiz_id}", response_model=QuizKey, dependencies=[Depends(require_key("quiz:read"))]
)
async def quiz_key(quiz_id: uuid.UUID, session: SessionDep) -> QuizKey:
    """Answers, plus who may take the quiz: core-service checks that before grading."""
    quiz = await session.get(Quiz, quiz_id)
    # An exam is never graded as a quiz: that would show its answers before the deadline.
    if quiz is None or quiz.exam_id is not None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Quiz not found")
    course = await session.get_one(Course, quiz.course_id)
    return QuizKey(
        id=quiz.id,
        course_id=course.id,
        owner_id=course.owner_id,
        class_id=course.class_id,
        level=quiz.dikw_level,
        questions=[
            QuizQuestionKey(
                id=q.id,
                concept_id=q.concept_id,
                concept=name,
                correct=q.correct,
                answer=q.options[q.correct],
                explanation=q.explanation,
                page=q.page,
            )
            for q, name in await _questions(session, quiz.id)
        ],
    )


@internal_router.delete(
    "/owners/{owner_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_key("owners:delete"))],
)
async def delete_owner(owner_id: uuid.UUID, session: SessionDep) -> Response:
    """Everything a deleted account uploaded, with the texts generated from it."""
    await erase_owner(session, owner_id)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
