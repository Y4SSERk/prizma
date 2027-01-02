"""The learning loop: grade a quiz, update mastery, unlock levels, schedule reviews (F12-F15)."""

import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Integer, cast, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.assessment import AssessmentState, ConceptResult, Graded
from core_service.clients import Quiz, QuizNotFound, ServiceClients, ServiceUnavailable
from core_service.db import SessionDep
from core_service.deps import ClientsDep, CurrentUser, GraphDep, SettingsDep, require_api_key
from core_service.learning import LEVELS, level_unlocked, next_review, next_step
from core_service.models import (
    ApiKeyScope,
    Attempt,
    Classroom,
    LevelMastered,
    Mastery,
    Membership,
    PredictionOutcome,
    User,
)
from core_service.schemas import (
    AnswerOut,
    AttemptIn,
    AttemptOut,
    ConceptMastery,
    CourseProgress,
    LevelResult,
    LevelState,
    OpenAnswerIn,
    OpenAnswerOut,
    OutcomeOut,
    ReviewOut,
)
from prizma_common.grading import missing_words
from prizma_common.kt import skill_prior

router = APIRouter(tags=["learning"])


async def _fetch_quiz(quiz_id: uuid.UUID, user: User, clients: ServiceClients, session) -> Quiz:
    missing = HTTPException(status.HTTP_404_NOT_FOUND, "Quiz not found")
    try:
        quiz = await clients.quiz(quiz_id)
    except QuizNotFound:
        raise missing from None
    except ServiceUnavailable:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Quizzes are unavailable, try again shortly"
        ) from None
    # Same rule as content-service: the course owner, or a member of its class.
    if quiz.owner_id != user.id and not (
        quiz.class_id and await session.get(Membership, (quiz.class_id, user.id))
    ):
        raise missing
    return quiz


async def mastered_levels(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID
) -> set[str]:
    return set(
        await session.scalars(
            select(LevelMastered.dikw_level).where(
                LevelMastered.user_id == user_id, LevelMastered.course_id == course_id
            )
        )
    )


async def lock_learner(session: AsyncSession, user_id: uuid.UUID) -> None:
    """One submission at a time per learner: two tabs must not read the same history."""
    await session.execute(select(User.id).where(User.id == user_id).with_for_update())


async def _can_preview(quiz: Quiz, user: User, session: AsyncSession) -> bool:
    """A teacher may open every level of their own class course."""
    if quiz.class_id is None or quiz.owner_id != user.id:
        return False
    room = await session.get(Classroom, quiz.class_id)
    return room is not None and room.teacher_id == user.id


def _check_answers(quiz: Quiz, body: AttemptIn) -> dict[uuid.UUID, int]:
    answers = {a.question_id: a.choice for a in body.answers}
    if len(answers) != len(body.answers):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A question is answered twice")
    concept_of = {q.id: q.concept_id for q in quiz.questions}
    if not set(answers) <= set(concept_of):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "An answer belongs to another quiz"
        )
    touched = (
        set(concept_of.values())
        if body.mode == "quiz"
        else {concept_of[question] for question in answers}
    )
    # Otherwise a learner could answer only the questions they are sure of.
    if any(c in touched and q not in answers for q, c in concept_of.items()):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Every question needs an answer")
    return answers


async def _history(session: AsyncSession, user_id: uuid.UUID, limit: int):
    rows = await session.execute(
        select(Attempt.concept_id, Attempt.dikw_level, Attempt.correct)
        .where(Attempt.user_id == user_id)
        .order_by(Attempt.seq.desc())
        .limit(limit)
    )
    return [((concept, level), correct) for concept, level, correct in rows][::-1]


async def _priors(session: AsyncSession, quiz: Quiz, user_id: uuid.UUID) -> dict[uuid.UUID, float]:
    """How other learners do on each concept (a class shares its course)."""
    concepts = {q.concept_id for q in quiz.questions}
    rows = await session.execute(
        select(Attempt.concept_id, func.sum(cast(Attempt.correct, Integer)), func.count())
        .where(
            Attempt.concept_id.in_(concepts),
            Attempt.dikw_level == quiz.level,
            Attempt.user_id != user_id,
        )
        .group_by(Attempt.concept_id)
    )
    found = {concept: skill_prior(int(correct), n) for concept, correct, n in rows}
    return {c: found.get(c, skill_prior(0, 0)) for c in concepts}


async def _save_mastery(
    session: AsyncSession, user: User, quiz: Quiz, results: list[ConceptResult], now: datetime
) -> None:
    found = await session.scalars(
        select(Mastery).where(
            Mastery.user_id == user.id,
            Mastery.dikw_level == quiz.level,
            Mastery.concept_id.in_([r.concept_id for r in results]),
        )
    )
    rows = {row.concept_id: row for row in found}
    # The last prediction was "will the next answer be right?": now we know.
    outcomes = [
        {"prediction_id": row.prediction_id, "label": str(int(r.first_answer_correct))}
        for r in results
        if (row := rows.get(r.concept_id)) is not None and row.prediction_id is not None
    ]
    if outcomes:
        await session.execute(insert(PredictionOutcome).on_conflict_do_nothing(), outcomes)
    for r in results:
        row = rows.get(r.concept_id)
        if row is None:
            row = Mastery(
                user_id=user.id,
                concept_id=r.concept_id,
                dikw_level=quiz.level,
                course_id=quiz.course_id,
            )
            session.add(row)
        row.quiz_id, row.concept = quiz.id, r.concept[:200]
        row.p, row.model_version = r.estimate.p, r.estimate.model_version
        row.prediction_id = r.estimate.prediction_id
        row.box, row.due_at = next_review(row.box, row.due_at, r.passed, now, r.half_life)
    await session.flush()


@dataclass(frozen=True, slots=True)
class Recorded:
    submission_id: uuid.UUID
    graded: list[Graded]
    concepts: list[ConceptResult]
    level_mastery: float
    unlocked: str | None  # the level these answers opened


async def record_answers(
    session: AsyncSession,
    user: User,
    quiz: Quiz,
    answers: dict[uuid.UUID, int],
    mastered: set[str],
    graph: Any,
    history_limit: int,
) -> Recorded:
    """Grade, store the attempts, update mastery and open the next level. Used by quizzes and
    exams; the caller holds the learner's lock and commits."""
    state: AssessmentState = await graph.ainvoke(
        {
            "quiz": quiz,
            "answers": answers,
            "history": await _history(session, user.id, history_limit),
            "priors": await _priors(session, quiz, user.id),
        }
    )
    graded, results = state["graded"], state["concepts"]

    submission_id = uuid.uuid4()
    # One statement; sorted RETURNING makes seq follow the order of the questions.
    await session.execute(
        insert(Attempt).returning(Attempt.seq, sort_by_parameter_order=True),
        [
            {
                "user_id": user.id,
                "submission_id": submission_id,
                "course_id": quiz.course_id,
                "quiz_id": quiz.id,
                "question_id": g.question.id,
                "concept_id": g.question.concept_id,
                "dikw_level": quiz.level,
                "choice": g.choice,
                "correct": g.correct,
            }
            for g in graded
        ],
    )
    await _save_mastery(session, user, quiz, results, datetime.now(UTC))

    level_mastery = float(
        await session.scalar(
            select(func.avg(Mastery.p)).where(
                Mastery.user_id == user.id,
                Mastery.course_id == quiz.course_id,
                Mastery.dikw_level == quiz.level,
            )
        )
    )
    unlocked = None
    if next_step(level_mastery) == "advance" and quiz.level not in mastered:
        session.add(LevelMastered(user_id=user.id, course_id=quiz.course_id, dikw_level=quiz.level))
        now_mastered = mastered | {quiz.level}
        opened = (
            lv
            for lv in LEVELS
            if level_unlocked(lv, now_mastered) and not level_unlocked(lv, mastered)
        )
        unlocked = next(opened, None)
    return Recorded(submission_id, graded, results, level_mastery, unlocked)


@router.post("/attempts", status_code=status.HTTP_201_CREATED, response_model=AttemptOut)
async def submit_attempt(
    body: AttemptIn,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
    clients: ClientsDep,
    graph: GraphDep,
) -> AttemptOut:
    quiz = await _fetch_quiz(body.quiz_id, user, clients, session)
    answers = _check_answers(quiz, body)
    await lock_learner(session, user.id)
    mastered = await mastered_levels(session, user.id, quiz.course_id)
    if not level_unlocked(quiz.level, mastered) and not await _can_preview(quiz, user, session):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Pass the quizzes of the levels before this one first"
        )

    done = await record_answers(
        session, user, quiz, answers, mastered, graph, settings.history_limit
    )
    await session.commit()

    return AttemptOut(
        submission_id=done.submission_id,
        course_id=quiz.course_id,
        score=sum(g.correct for g in done.graded),
        total=len(done.graded),
        answers=[
            AnswerOut(
                question_id=g.question.id,
                correct=g.correct,
                page=g.question.page,
                explanation=g.question.explanation if g.correct else None,
            )
            for g in done.graded
        ],
        concepts=[
            ConceptMastery(
                concept_id=r.concept_id,
                concept=r.concept,
                mastery=round(r.estimate.p, 3),
                next_step=r.next_step,
            )
            for r in done.concepts
        ],
        level=LevelResult(
            level=quiz.level,
            mastery=round(done.level_mastery, 3),
            next_step=next_step(done.level_mastery),
        ),
        unlocked_level=done.unlocked,
        model_version=done.concepts[0].estimate.model_version,
    )


@router.post("/open-answers", response_model=OpenAnswerOut)
async def grade_open_answer(
    body: OpenAnswerIn, user: CurrentUser, session: SessionDep, clients: ClientsDep
) -> OpenAnswerOut:
    """Practice in the learner's own words (F16). An estimate: it changes neither mastery nor
    marks, and nothing is stored. Only for a question already answered right, because the reply
    holds the answer."""
    quiz = await _fetch_quiz(body.quiz_id, user, clients, session)
    question = next((q for q in quiz.questions if q.id == body.question_id), None)
    if question is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Question not found")
    solved = await session.scalar(
        select(Attempt.seq)
        .where(
            Attempt.user_id == user.id,
            Attempt.quiz_id == quiz.id,
            Attempt.question_id == question.id,
            Attempt.correct,
        )
        .limit(1)
    )
    if solved is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Choose the right answer first")
    await session.rollback()  # no connection is held while the model works
    try:
        grade = await clients.grade(body.answer, [f"{question.answer} {question.explanation}"])
    except ServiceUnavailable:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Answers cannot be read right now, try again later"
        ) from None
    return OpenAnswerOut(
        grade=grade,
        reference=question.explanation,
        missing=missing_words(body.answer, question.explanation),
        page=question.page,
    )


async def _course_progress(
    session: AsyncSession, user_id: uuid.UUID, course_ids: list[uuid.UUID]
) -> list[CourseProgress]:
    rows = await session.scalars(
        select(Mastery)
        .where(Mastery.user_id == user_id, Mastery.course_id.in_(course_ids))
        .order_by(Mastery.p, Mastery.concept)
    )
    concepts: dict[tuple[uuid.UUID, str], list[Mastery]] = defaultdict(list)
    for row in rows:
        concepts[row.course_id, row.dikw_level].append(row)
    mastered: dict[uuid.UUID, set[str]] = defaultdict(set)
    for course_id, level in await session.execute(
        select(LevelMastered.course_id, LevelMastered.dikw_level).where(
            LevelMastered.user_id == user_id, LevelMastered.course_id.in_(course_ids)
        )
    ):
        mastered[course_id].add(level)
    counts = {
        course_id: (n, int(correct))
        for course_id, n, correct in await session.execute(
            select(Attempt.course_id, func.count(), func.sum(cast(Attempt.correct, Integer)))
            .where(Attempt.user_id == user_id, Attempt.course_id.in_(course_ids))
            .group_by(Attempt.course_id)
        )
    }
    out = []
    for course_id in course_ids:
        levels = []
        for level in LEVELS:
            found = concepts[course_id, level]
            mean = sum(m.p for m in found) / len(found) if found else None
            levels.append(
                LevelState(
                    level=level,
                    unlocked=level_unlocked(level, mastered[course_id]),
                    mastered=level in mastered[course_id],
                    mastery=None if mean is None else round(mean, 3),
                    next_step=None if mean is None else next_step(mean),
                    concepts=[
                        ConceptMastery(
                            concept_id=m.concept_id,
                            concept=m.concept,
                            mastery=round(m.p, 3),
                            next_step=next_step(m.p),
                        )
                        for m in found
                    ],
                )
            )
        answered, correct = counts.get(course_id, (0, 0))
        out.append(
            CourseProgress(course_id=course_id, answered=answered, correct=correct, levels=levels)
        )
    return out


@router.get("/progress", response_model=list[CourseProgress])
async def my_progress(user: CurrentUser, session: SessionDep) -> list[CourseProgress]:
    """Every course the learner has answered questions on, the most recent first."""
    ids = await session.scalars(
        select(Attempt.course_id)
        .where(Attempt.user_id == user.id)
        .group_by(Attempt.course_id)
        .order_by(func.max(Attempt.seq).desc())
        .limit(50)
    )
    return await _course_progress(session, user.id, list(ids))


@router.get("/progress/{course_id}", response_model=CourseProgress)
async def course_progress(
    course_id: uuid.UUID, user: CurrentUser, session: SessionDep
) -> CourseProgress:
    """The caller's own progress. content-service reads it (with the caller's token) to decide
    whether a deeper level is open."""
    return (await _course_progress(session, user.id, [course_id]))[0]


@router.get("/reviews", response_model=list[ReviewOut])
async def my_reviews(
    user: CurrentUser,
    session: SessionDep,
    due_only: Annotated[bool, Query()] = True,
) -> list[ReviewOut]:
    query = select(Mastery).where(Mastery.user_id == user.id).order_by(Mastery.due_at).limit(200)
    if due_only:
        query = query.where(Mastery.due_at <= datetime.now(UTC))
    return [
        ReviewOut(
            course_id=m.course_id,
            quiz_id=m.quiz_id,
            concept_id=m.concept_id,
            concept=m.concept,
            level=m.dikw_level,
            mastery=round(m.p, 3),
            box=m.box,
            due_at=m.due_at,
        )
        for m in await session.scalars(query)
    ]


@router.get(
    "/internal/outcomes",
    response_model=list[OutcomeOut],
    dependencies=[Depends(require_api_key(ApiKeyScope.OUTCOMES_READ))],
)
async def prediction_outcomes(
    session: SessionDep,
    since: datetime,
    limit: Annotated[int, Query(ge=1, le=5000)] = 5000,
) -> list[PredictionOutcome]:
    """Delayed labels for the monitoring DAG: a prediction id and what the learner then did."""
    return list(
        await session.scalars(
            select(PredictionOutcome)
            .where(PredictionOutcome.created_at >= since)
            .order_by(PredictionOutcome.created_at)
            .limit(limit)
        )
    )
