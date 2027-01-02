"""Exams (F19): a teacher publishes one to a class with a deadline; each student has one attempt.

The questions are new ones, written for the exam, and the teacher reads them before publishing.
Answers and scores stay hidden until the deadline, so that nobody can pass them on. What a student
answers feeds knowledge tracing like a quiz does.
"""

import random
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.clients import (
    CourseNotFound,
    CourseNotReady,
    Quiz,
    QuizQuestion,
    ServiceClients,
    ServiceUnavailable,
    TooManyExams,
)
from core_service.db import SessionDep
from core_service.deps import ClientsDep, CurrentUser, GraphDep, SettingsDep
from core_service.learning import LEVELS
from core_service.models import Classroom, Exam, ExamSubmission, Membership, User
from core_service.routers.classes import is_in_class, taught_class
from core_service.routers.learning import lock_learner, mastered_levels, record_answers
from core_service.schemas import (
    ExamAnswersIn,
    ExamDetail,
    ExamIn,
    ExamOut,
    ExamQuestionOut,
    ExamResult,
    ExamStatus,
    PublishIn,
)

router = APIRouter(tags=["exams"])

GRACE = timedelta(seconds=60)  # for answers sent at the last second over a slow connection
SHORTEST, LONGEST = timedelta(minutes=5), timedelta(days=180)
MIN_QUESTIONS = 3
DRAFTS_PER_DAY = 5  # each costs up to eight calls of the free LLM quota
BLANK = -1


def _missing() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Exam not found")


def _too_many() -> HTTPException:
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS, f"At most {DRAFTS_PER_DAY} new exams a day per class"
    )


def _unavailable() -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE, "Lessons are unavailable, try again shortly"
    )


def _over(exam: Exam, now: datetime) -> bool:
    return exam.due_at is not None and now > exam.due_at + GRACE


async def _find(
    exam_id: uuid.UUID, user: User, session: AsyncSession, *, lock: bool = False
) -> tuple[Exam, bool]:
    """(exam, whether the caller teaches it). A draft does not exist for students."""
    exam = await session.get(Exam, exam_id, with_for_update=lock)
    if exam is None:
        raise _missing()
    room = await session.get_one(Classroom, exam.class_id)
    if room.teacher_id == user.id:
        return exam, True
    if exam.due_at is None or not await is_in_class(exam.class_id, user.id, session):
        raise _missing()
    return exam, False


async def _taught(
    exam_id: uuid.UUID, user: User, session: AsyncSession, *, lock: bool = False
) -> Exam:
    exam, teaches = await _find(exam_id, user, session, lock=lock)
    if not teaches:
        raise _missing()
    return exam


def _out(
    exam: Exam,
    now: datetime,
    *,
    submission: ExamSubmission | None = None,
    submissions: int | None = None,
) -> ExamOut:
    over = _over(exam, now)
    state: ExamStatus = "open"
    if exam.due_at is None:
        state = "draft"
    elif over:
        state = "closed"
    elif submission is not None:
        state = "submitted"
    return ExamOut(
        id=exam.id,
        class_id=exam.class_id,
        course_id=exam.course_id,
        title=exam.title,
        levels=exam.levels,
        status=state,
        due_at=exam.due_at,
        total=len(exam.questions),
        score=submission.score if submission and over else None,
        submissions=submissions,
    )


def _question(q: dict[str, Any], *, key: bool, **extra: int | None) -> ExamQuestionOut:
    shown = ("id", "level", "concept", "stem", "options")
    if key:
        shown += ("correct", "explanation", "page")
    return ExamQuestionOut(**{k: q[k] for k in shown}, **extra)


async def _write(exam: Exam, clients: ServiceClients) -> None:
    try:
        await clients.write_exam(exam.id, exam.course_id, exam.class_id, exam.levels)
    except CourseNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Lesson not found") from None
    except CourseNotReady:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "The lesson is still being read, try again in a minute"
        ) from None
    except TooManyExams:
        raise _too_many() from None
    except ServiceUnavailable:
        raise _unavailable() from None


@router.post(
    "/classes/{class_id}/exams", status_code=status.HTTP_201_CREATED, response_model=ExamOut
)
async def create_exam(
    class_id: uuid.UUID, body: ExamIn, user: CurrentUser, session: SessionDep, clients: ClientsDep
) -> ExamOut:
    """A draft: its questions are being written from a lesson of this class."""
    await taught_class(class_id, user, session)
    now = datetime.now(UTC)
    recent = await session.scalar(
        select(func.count())
        .select_from(Exam)
        .where(Exam.class_id == class_id, Exam.created_at > now - timedelta(days=1))
    )
    if (recent or 0) >= DRAFTS_PER_DAY:
        raise _too_many()
    exam = Exam(
        id=uuid.uuid4(),
        class_id=class_id,
        course_id=body.course_id,
        title=body.title,
        levels=[lv for lv in LEVELS if lv in body.levels],
        questions=[],
    )
    await _write(exam, clients)  # first: nothing is stored when the lesson is not the class's
    session.add(exam)
    await session.commit()
    return _out(exam, now, submissions=0)


@router.post("/exams/{exam_id}/retry", status_code=status.HTTP_204_NO_CONTENT)
async def retry_exam(
    exam_id: uuid.UUID, user: CurrentUser, session: SessionDep, clients: ClientsDep
) -> Response:
    """Write the questions that are missing, after a failure."""
    exam = await _taught(exam_id, user, session)
    if exam.due_at is None:
        await _write(exam, clients)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/exams", response_model=list[ExamOut])
async def my_exams(
    user: CurrentUser,
    session: SessionDep,
    class_id: Annotated[uuid.UUID | None, Query(description="Only this class")] = None,
) -> list[ExamOut]:
    """Exams of the classes the caller teaches (drafts too) or belongs to, the latest first."""
    taught = Exam.class_id.in_(select(Classroom.id).where(Classroom.teacher_id == user.id))
    joined = Exam.class_id.in_(select(Membership.class_id).where(Membership.user_id == user.id))
    sent = (
        select(func.count())
        .where(ExamSubmission.exam_id == Exam.id)
        .correlate(Exam)
        .scalar_subquery()
    )
    query = (
        select(Exam, taught, sent, ExamSubmission)
        .outerjoin(
            ExamSubmission,
            (ExamSubmission.exam_id == Exam.id) & (ExamSubmission.user_id == user.id),
        )
        .where(taught | (joined & Exam.due_at.is_not(None)))
        .order_by(Exam.created_at.desc())
        .limit(100)
    )
    if class_id is not None:
        query = query.where(Exam.class_id == class_id)
    now = datetime.now(UTC)
    return [
        _out(exam, now, submission=own, submissions=count if teaches else None)
        for exam, teaches, count, own in await session.execute(query)
    ]


@router.get("/exams/{exam_id}", response_model=ExamDetail)
async def get_exam(
    exam_id: uuid.UUID, user: CurrentUser, session: SessionDep, clients: ClientsDep
) -> ExamDetail:
    exam, teaches = await _find(exam_id, user, session)
    now = datetime.now(UTC)
    if teaches and exam.due_at is None:
        try:
            writing, questions = await clients.exam_questions(exam.id)
        except ServiceUnavailable:
            raise _unavailable() from None
        out = _out(exam, now, submissions=0).model_dump() | {"total": len(questions)}
        return ExamDetail(
            **out, writing=writing, questions=[_question(q, key=True) for q in questions]
        )
    if teaches:
        rows = (
            await session.execute(
                select(ExamSubmission, User.email)
                .join(User, User.id == ExamSubmission.user_id)
                .where(ExamSubmission.exam_id == exam.id)
                .order_by(ExamSubmission.score.desc(), User.email)
            )
        ).all()
        right = Counter(
            q["id"]
            for sent, _ in rows
            for q in exam.questions
            if sent.answers.get(q["id"]) == q["correct"]
        )
        return ExamDetail(
            **_out(exam, now, submissions=len(rows)).model_dump(),
            questions=[_question(q, key=True, right=right[q["id"]]) for q in exam.questions],
            results=[
                ExamResult(
                    user_id=s.user_id, email=email, score=s.score, submitted_at=s.submitted_at
                )
                for s, email in rows
            ],
        )
    own = await session.get(ExamSubmission, (exam.id, user.id))
    out = _out(exam, now, submission=own)
    over = out.status == "closed"
    questions = [] if out.status == "submitted" else list(exam.questions)
    # Each student has their own order: neighbours are not on the same question.
    random.Random(f"{exam.id}{user.id}").shuffle(questions)  # noqa: S311 (layout, not a secret)
    chosen = own.answers if own and over else {}
    return ExamDetail(
        **out.model_dump(),
        questions=[_question(q, key=over, choice=chosen.get(q["id"])) for q in questions],
    )


@router.post("/exams/{exam_id}/publish", response_model=ExamOut)
async def publish_exam(
    exam_id: uuid.UUID,
    body: PublishIn,
    user: CurrentUser,
    session: SessionDep,
    clients: ClientsDep,
) -> ExamOut:
    """Open the exam to the class until ``due_at``. Publishing again only moves the deadline, and
    only while the exam is open: afterwards the answers are out."""
    exam = await _taught(exam_id, user, session, lock=True)
    now = datetime.now(UTC)
    if not now + SHORTEST <= body.due_at <= now + LONGEST:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "The deadline must be between 5 minutes and 180 days from now",
        )
    if _over(exam, now):
        raise HTTPException(status.HTTP_409_CONFLICT, "This exam is over")
    if exam.due_at is None:
        try:
            writing, questions = await clients.exam_questions(exam.id)
        except ServiceUnavailable:
            raise _unavailable() from None
        if writing != "ready":
            raise HTTPException(status.HTTP_409_CONFLICT, "The questions are not ready yet")
        dropped = {str(q) for q in body.dropped}
        exam.questions = [q for q in questions if q["id"] not in dropped]
        if len(exam.questions) < MIN_QUESTIONS:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"Keep at least {MIN_QUESTIONS} questions"
            )
    elif body.dropped:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Questions cannot change once the exam is published"
        )
    exam.due_at = body.due_at
    sent = select(func.count()).where(ExamSubmission.exam_id == exam.id)
    count = await session.scalar(sent)
    await session.commit()
    return _out(exam, now, submissions=count)


def _as_quizzes(exam: Exam) -> list[Quiz]:
    """Knowledge tracing works per level: one quiz for each, in the order of the levels."""
    quizzes = []
    for level in exam.levels:
        found = [q for q in exam.questions if q["level"] == level]
        if not found:
            continue
        quizzes.append(
            Quiz(
                id=uuid.UUID(found[0]["quiz_id"]),
                course_id=exam.course_id,
                owner_id=exam.class_id,  # unused when grading
                class_id=exam.class_id,
                level=level,
                questions=tuple(
                    QuizQuestion(
                        id=uuid.UUID(q["id"]),
                        concept_id=uuid.UUID(q["concept_id"]),
                        concept=q["concept"],
                        correct=q["correct"],
                        answer=q["options"][q["correct"]],
                        explanation=q["explanation"],
                        page=q["page"],
                    )
                    for q in found
                ),
            )
        )
    return quizzes


@router.post(
    "/exams/{exam_id}/submission", status_code=status.HTTP_201_CREATED, response_model=ExamOut
)
async def submit_exam(
    exam_id: uuid.UUID,
    body: ExamAnswersIn,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
    graph: GraphDep,
) -> ExamOut:
    """The one attempt. The score is not returned: it is shown after the deadline."""
    exam, teaches = await _find(exam_id, user, session)
    if teaches:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Teachers do not sit their own exam")
    await lock_learner(session, user.id)
    now = datetime.now(UTC)
    if await session.get(ExamSubmission, (exam.id, user.id)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You have already handed in this exam")
    if _over(exam, now):
        raise HTTPException(status.HTTP_409_CONFLICT, "The deadline has passed")
    answers = {a.question_id: a.choice for a in body.answers}
    known = {uuid.UUID(q["id"]) for q in exam.questions}
    if len(answers) != len(body.answers) or not set(answers) <= known:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "An answer is given twice or not of this exam"
        )
    score = 0
    for quiz in _as_quizzes(exam):
        done = await record_answers(
            session,
            user,
            quiz,
            {q.id: answers.get(q.id, BLANK) for q in quiz.questions},
            await mastered_levels(session, user.id, quiz.course_id),
            graph,
            settings.history_limit,
        )
        score += sum(g.correct for g in done.graded)
    sent = ExamSubmission(
        exam_id=exam.id,
        user_id=user.id,
        score=score,
        answers={str(q): choice for q, choice in answers.items()},
    )
    session.add(sent)
    await session.commit()
    return _out(exam, now, submission=sent)


@router.delete("/exams/{exam_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_exam(exam_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> Response:
    """With its submissions. What the students learnt from it stays in their progress."""
    await session.delete(await _taught(exam_id, user, session))
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
