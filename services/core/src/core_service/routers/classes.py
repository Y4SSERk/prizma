"""Classroom-lite: a teacher creates a class, students join by code or QR (F02, F03).

Somebody else's class is reported as missing, never as forbidden, so ids cannot be probed.
"""

import io
import logging
import secrets
import uuid
from collections import defaultdict

import segno
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.clients import CourseNotFound, ServiceUnavailable
from core_service.db import SessionDep
from core_service.deps import ClientsDep, CurrentUser, SettingsDep
from core_service.learning import LEVELS, average_profile, next_step, student_status
from core_service.models import (
    Attempt,
    Classroom,
    LevelMastered,
    Mastery,
    Membership,
    MIProfile,
    Role,
    User,
)
from core_service.schemas import (
    CellOut,
    ClassDetail,
    ClassGroup,
    ClassIn,
    ClassMasteryOut,
    ClassOut,
    ClassProfileOut,
    ConceptRow,
    JoinIn,
    StudentRow,
)
from prizma_common.auth import require_role

router = APIRouter(prefix="/classes", tags=["classes"])

# No 0/O, 1/I/L: the code is read aloud and typed from a board.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 8
MAX_PROFILES = 500  # what inference-service groups at once

log = logging.getLogger(__name__)


def new_join_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Class not found")


async def taught_class(class_id: uuid.UUID, user: User, session: AsyncSession) -> Classroom:
    room = await session.get(Classroom, class_id)
    if room is None or room.teacher_id != user.id:
        raise _not_found()
    return room


async def is_in_class(class_id: uuid.UUID, user_id: uuid.UUID, session: AsyncSession) -> bool:
    return await session.get(Membership, (class_id, user_id)) is not None


async def _member_count(class_id: uuid.UUID, session: AsyncSession) -> int:
    count = select(func.count()).select_from(Membership).where(Membership.class_id == class_id)
    return await session.scalar(count) or 0


def _class_out(room: Classroom, user: User, members: int) -> ClassOut:
    teaches = room.teacher_id == user.id
    return ClassOut(
        id=room.id,
        name=room.name,
        is_teacher=teaches,
        member_count=members,
        join_code=room.join_code if teaches else None,
        created_at=room.created_at,
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=ClassOut,
    dependencies=[Depends(require_role(Role.TEACHER))],
)
async def create_class(body: ClassIn, user: CurrentUser, session: SessionDep) -> ClassOut:
    for _ in range(3):  # a code clash is next to impossible, but costs nothing to retry
        room = Classroom(id=uuid.uuid4(), teacher_id=user.id, name=body.name)
        room.join_code = new_join_code()
        try:
            async with session.begin_nested():
                session.add(room)
        except IntegrityError:
            continue
        await session.commit()
        await session.refresh(room)
        return _class_out(room, user, 0)
    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Could not create a join code")


@router.get("", response_model=list[ClassOut])
async def my_classes(user: CurrentUser, session: SessionDep) -> list[ClassOut]:
    """Classes the caller teaches or belongs to."""
    joined = select(Membership.class_id).where(Membership.user_id == user.id)
    members = (
        select(func.count())
        .where(Membership.class_id == Classroom.id)
        .correlate(Classroom)
        .scalar_subquery()
    )
    rows = await session.execute(
        select(Classroom, members)
        .where((Classroom.teacher_id == user.id) | Classroom.id.in_(joined))
        .order_by(Classroom.created_at.desc())
        .limit(100)
    )
    return [_class_out(room, user, count) for room, count in rows]


@router.post("/join", response_model=ClassOut, dependencies=[Depends(require_role(Role.STUDENT))])
async def join_class(body: JoinIn, user: CurrentUser, session: SessionDep) -> ClassOut:
    """Joining twice is harmless: the QR code may be scanned again."""
    room = await session.scalar(select(Classroom).where(Classroom.join_code == body.code))
    if room is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No class has this code")
    await session.execute(
        insert(Membership).values(class_id=room.id, user_id=user.id).on_conflict_do_nothing()
    )
    await session.commit()
    return _class_out(room, user, await _member_count(room.id, session))


@router.get("/{class_id}", response_model=ClassDetail)
async def get_class(class_id: uuid.UUID, user: CurrentUser, session: SessionDep) -> ClassDetail:
    """Also content-service's access check, made with the caller's own token."""
    # One query: every page of a shared lesson asks this.
    members_of = select(func.count()).where(Membership.class_id == class_id).scalar_subquery()
    found = (
        await session.execute(
            select(Classroom, Membership.user_id, members_of, MIProfile.scores)
            .outerjoin(
                Membership, (Membership.class_id == Classroom.id) & (Membership.user_id == user.id)
            )
            .outerjoin(MIProfile, MIProfile.user_id == user.id)
            .where(Classroom.id == class_id)
        )
    ).first()
    if found is None:
        raise _not_found()
    room, member, count, scores = found
    if room.teacher_id != user.id:
        if member is None:
            raise _not_found()
        return ClassDetail(**_class_out(room, user, count).model_dump(), my_scores=scores)
    rows = await session.execute(
        select(User.id, User.email, Membership.joined_at, MIProfile.user_id.is_not(None))
        .join(Membership, Membership.user_id == User.id)
        .outerjoin(MIProfile, MIProfile.user_id == User.id)
        .where(Membership.class_id == class_id)
        .order_by(Membership.joined_at)
    )
    members = [
        {"id": i, "email": email, "joined_at": joined, "has_profile": has}
        for i, email, joined, has in rows
    ]
    return ClassDetail(**_class_out(room, user, len(members)).model_dump(), members=members)


@router.get("/{class_id}/profile", response_model=ClassProfileOut)
async def class_profile(
    class_id: uuid.UUID, user: CurrentUser, session: SessionDep, clients: ClientsDep
) -> ClassProfileOut:
    """The class average and its groups (F17): what a shared lesson is adapted to. Teacher only.
    Without inference-service the class is one group, as it was before groups existed."""
    await taught_class(class_id, user, session)
    rows = (
        await session.execute(
            select(MIProfile.user_id, MIProfile.scores)
            .join(Membership, Membership.user_id == MIProfile.user_id)
            .where(Membership.class_id == class_id)
            .order_by(Membership.joined_at, MIProfile.user_id)
            .limit(MAX_PROFILES)
        )
    ).all()
    ids, profiles = [r[0] for r in rows], [r[1] for r in rows]
    average = average_profile(profiles)
    groups = [ClassGroup(scores=average, members=ids)]
    if profiles:
        try:
            groups = [
                ClassGroup(scores=g.scores, members=[ids[i] for i in g.members])
                for g in await clients.groups(profiles)
            ]
        except ServiceUnavailable:
            log.warning("class not grouped", extra={"class_id": str(class_id)})
    return ClassProfileOut(
        class_id=class_id,
        scores=average,
        members=await _member_count(class_id, session),
        profiles=len(profiles),
        groups=groups,
    )


@router.get("/{class_id}/courses/{course_id}/mastery", response_model=ClassMasteryOut)
async def class_mastery(
    class_id: uuid.UUID,
    course_id: uuid.UUID,
    user: CurrentUser,
    session: SessionDep,
    clients: ClientsDep,
) -> ClassMasteryOut:
    """The teacher's dashboard (F18): mastery per concept and per student, for one shared lesson.
    Only lessons of this class: what students do with their own PDFs is theirs."""
    await taught_class(class_id, user, session)
    missing = HTTPException(status.HTTP_404_NOT_FOUND, "Lesson not found")
    try:
        course = await clients.course(course_id)
    except CourseNotFound:
        raise missing from None
    except ServiceUnavailable:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Lessons are unavailable, try again shortly"
        ) from None
    if course.class_id != class_id:
        raise missing
    members = select(Membership.user_id).where(Membership.class_id == class_id)
    marks = list(
        await session.scalars(
            select(Mastery).where(Mastery.course_id == course_id, Mastery.user_id.in_(members))
        )
    )
    activity = {
        who: (count, last)
        for who, count, last in await session.execute(
            select(Attempt.user_id, func.count(), func.max(Attempt.created_at))
            .where(Attempt.course_id == course_id, Attempt.user_id.in_(members))
            .group_by(Attempt.user_id)
        )
    }
    mastered: dict[uuid.UUID, set[str]] = defaultdict(set)
    for who, level in await session.execute(
        select(LevelMastered.user_id, LevelMastered.dikw_level).where(
            LevelMastered.course_id == course_id, LevelMastered.user_id.in_(members)
        )
    ):
        mastered[who].add(level)
    people = await session.execute(
        select(User.id, User.email)
        .join(Membership, Membership.user_id == User.id)
        .where(Membership.class_id == class_id)
    )

    cells: dict[tuple[uuid.UUID, str], list[float]] = defaultdict(list)
    by_student: dict[uuid.UUID, list[Mastery]] = defaultdict(list)
    names = dict(course.concepts)
    for m in marks:
        cells[m.concept_id, m.dikw_level].append(m.p)
        by_student[m.user_id].append(m)
        names.setdefault(m.concept_id, m.concept)
    students = []
    for who, email in people:
        own = by_student[who]
        mean = sum(m.p for m in own) / len(own) if own else None
        answered, last = activity.get(who, (0, None))
        low = min(own, key=lambda m: m.p, default=None)
        students.append(
            StudentRow(
                id=who,
                email=email,
                status=student_status(mean),
                mastery=None if mean is None else round(mean, 3),
                answered=answered,
                last_answer=last,
                mastered=[lv for lv in LEVELS if lv in mastered[who]],
                weakest=low.concept if low and next_step(low.p) != "advance" else None,
            )
        )
    order = {"behind": 0, "not_started": 1, "on_track": 2}
    students.sort(key=lambda s: (order[s.status], s.mastery or 0, s.email))
    return ClassMasteryOut(
        course_id=course_id,
        title=course.title,
        concepts=[
            ConceptRow(
                concept_id=concept_id,
                concept=name,
                levels={
                    lv: CellOut(mastery=round(sum(found) / len(found), 3), students=len(found))
                    for lv in LEVELS
                    if (found := cells.get((concept_id, lv)))
                },
            )
            for concept_id, name in names.items()
        ],
        students=students,
    )


@router.get("/{class_id}/qr.svg")
async def class_qr(
    class_id: uuid.UUID, user: CurrentUser, session: SessionDep, settings: SettingsDep
) -> Response:
    room = await taught_class(class_id, user, session)
    url = f"{settings.public_url.rstrip('/')}/join?code={room.join_code}"
    out = io.BytesIO()
    segno.make(url, error="m").save(out, kind="svg", scale=8, border=2, xmldecl=False)
    return Response(out.getvalue(), media_type="image/svg+xml")


@router.delete("/{class_id}/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_member(
    class_id: uuid.UUID, user_id: uuid.UUID, user: CurrentUser, session: SessionDep
) -> Response:
    """The teacher removes a student, or a student leaves."""
    if user_id != user.id:
        await taught_class(class_id, user, session)
    await session.execute(
        delete(Membership).where(Membership.class_id == class_id, Membership.user_id == user_id)
    )
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
