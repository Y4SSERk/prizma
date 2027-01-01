"""Classroom-lite: a teacher creates a class, students join by code or QR (F02, F03).

Somebody else's class is reported as missing, never as forbidden, so ids cannot be probed.
"""

import io
import secrets
import uuid

import segno
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.db import SessionDep
from core_service.deps import CurrentUser, SettingsDep
from core_service.learning import average_profile
from core_service.models import Classroom, Membership, MIProfile, Role, User
from core_service.schemas import ClassDetail, ClassIn, ClassOut, ClassProfileOut, JoinIn
from prizma_common.auth import require_role

router = APIRouter(prefix="/classes", tags=["classes"])

# No 0/O, 1/I/L: the code is read aloud and typed from a board.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 8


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
    room = await session.get(Classroom, class_id)
    if room is None:
        raise _not_found()
    if room.teacher_id != user.id:
        if not await is_in_class(class_id, user.id, session):
            raise _not_found()
        count = await _member_count(class_id, session)
        return ClassDetail(**_class_out(room, user, count).model_dump())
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
    class_id: uuid.UUID, user: CurrentUser, session: SessionDep
) -> ClassProfileOut:
    """The class average: what the shared lesson is adapted to. Teacher only."""
    await taught_class(class_id, user, session)
    profiles = list(
        await session.scalars(
            select(MIProfile.scores)
            .join(Membership, Membership.user_id == MIProfile.user_id)
            .where(Membership.class_id == class_id)
        )
    )
    return ClassProfileOut(
        class_id=class_id,
        scores=average_profile(profiles),
        members=await _member_count(class_id, session),
        profiles=len(profiles),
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
