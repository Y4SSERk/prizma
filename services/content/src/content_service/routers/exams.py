"""Exam questions (F19), for core-service only: it owns exams, decides who sees them and grades.

Caddy does not route /internal. Exam questions are new ones: the practice quiz shows its answers.
"""

import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from content_service import jobqueue
from content_service.db import SessionDep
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
from content_service.pipeline.quiz import CONCEPTS
from content_service.processing import QUIZ_KIND
from content_service.schemas import ConceptRef, CourseKey, ExamIn, ExamQuestion, ExamQuestions
from prizma_common.apikeys import require_key

router = APIRouter(prefix="/internal", tags=["internal"])

EXAMS_PER_DAY = 5  # per lesson; each costs up to eight calls of the free LLM quota


@router.get(
    "/courses/{course_id}",
    response_model=CourseKey,
    dependencies=[Depends(require_key("quiz:read"))],
)
async def course_key(course_id: uuid.UUID, session: SessionDep) -> CourseKey:
    course = await session.get(Course, course_id)
    if course is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found")
    concepts = await session.execute(
        select(Concept.id, Concept.name)
        .where(Concept.course_id == course_id)
        .order_by(Concept.score.desc(), Concept.first_chunk_ord)
        .limit(CONCEPTS)  # those the quizzes ask about
    )
    return CourseKey(
        id=course.id,
        title=course.title,
        status=course.status,
        class_id=course.class_id,
        concepts=[ConceptRef(id=i, name=name) for i, name in concepts],
    )


async def _jobs(session: AsyncSession, exam_id: uuid.UUID) -> dict[str, str]:
    """Level -> status of its latest job."""
    rows = await session.execute(
        select(Job.payload["level"].astext, Job.status)
        .where(Job.kind == QUIZ_KIND, Job.payload.contains({"exam_id": str(exam_id)}))
        .order_by(Job.created_at)
    )
    return {level: state for level, state in rows}


@router.post(
    "/exams",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_key("exams:write"))],
)
async def write_exam(body: ExamIn, session: SessionDep) -> dict[str, int]:
    """Queue the questions of each level. Asking again only retries what is missing."""
    # Locked: two identical requests must not both queue.
    course = await session.scalar(
        select(Course).where(Course.id == body.course_id).with_for_update()
    )
    if course is None or course.class_id != body.class_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found")
    if course.status != CourseStatus.READY:
        raise HTTPException(status.HTTP_409_CONFLICT, "The lesson is not ready yet")
    today = select(Job.payload["exam_id"].astext).where(
        Job.kind == QUIZ_KIND,
        Job.payload.contains({"course_id": str(course.id)}),
        Job.payload.has_key("exam_id"),
        Job.created_at > datetime.now(UTC) - timedelta(days=1),
    )
    exams = set(await session.scalars(today))
    # Counted here too: in core, deleting an exam gives its place back.
    if str(body.exam_id) not in exams and len(exams) >= EXAMS_PER_DAY:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many exams today")
    written = set(
        await session.scalars(select(Quiz.dikw_level).where(Quiz.exam_id == body.exam_id))
    )
    jobs = await _jobs(session, body.exam_id)
    active = {lv for lv, state in jobs.items() if state in (JobStatus.QUEUED, JobStatus.RUNNING)}
    todo = [lv for lv in DikwLevel if lv in body.levels and lv not in written | active]
    for level in todo:
        payload = {"course_id": str(course.id), "level": level, "exam_id": str(body.exam_id)}
        jobqueue.enqueue(session, QUIZ_KIND, course.owner_id, payload)
    await session.commit()
    return {"queued": len(todo)}


@router.get(
    "/exams/{exam_id}",
    response_model=ExamQuestions,
    dependencies=[Depends(require_key("quiz:read"))],
)
async def exam_questions(exam_id: uuid.UUID, session: SessionDep) -> ExamQuestions:
    jobs = await _jobs(session, exam_id)
    rows = (
        await session.execute(
            select(QuizQuestion, Quiz.id, Quiz.dikw_level, Concept.name)
            .join(Quiz, Quiz.id == QuizQuestion.quiz_id)
            .join(Concept, Concept.id == QuizQuestion.concept_id)
            .where(Quiz.exam_id == exam_id)
            .order_by(QuizQuestion.ord)
        )
    ).all()
    if not jobs and not rows:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Exam not found")
    written = {level for _, _, level, _ in rows}
    missing = {state for level, state in jobs.items() if level not in written}
    order = list(DikwLevel)
    return ExamQuestions(
        status="ready" if not missing else "failed" if JobStatus.FAILED in missing else "writing",
        questions=[
            ExamQuestion(
                id=q.id,
                quiz_id=quiz_id,
                level=level,
                concept_id=q.concept_id,
                concept=name,
                stem=q.stem,
                options=q.options,
                correct=q.correct,
                explanation=q.explanation,
                page=q.page,
            )
            for q, quiz_id, level, name in sorted(rows, key=lambda r: order.index(r[2]))
        ],
    )
