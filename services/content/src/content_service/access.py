"""Who may read a course: its owner, and the members of the class it is shared with.

Anything else is reported as missing, not forbidden (BOLA, OWASP API #1).
"""

import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from content_service.core_client import ClassAccess, ClassProfile, CoreClient, CoreUnavailable
from content_service.db import SessionDep
from content_service.models import Course, DikwLevel
from content_service.pipeline.routing import DEFAULT_PROFILE, nearest_group, top_intelligences
from prizma_common.auth import CurrentPrincipal, Principal


def _core_down() -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Accounts are unavailable, try again shortly",
        headers={"Retry-After": "5"},
    )


class Caller:
    """The verified principal plus what core-service says about them."""

    def __init__(self, request: Request, principal: CurrentPrincipal) -> None:
        self.principal: Principal = principal
        self.authorization = request.headers["authorization"]
        self.core: CoreClient = request.app.state.core
        self._access: dict[uuid.UUID, ClassAccess | None] = {}  # of this request only

    @property
    def id(self) -> uuid.UUID:
        return uuid.UUID(self.principal.sub)

    async def class_access(self, class_id: uuid.UUID) -> ClassAccess | None:
        if class_id not in self._access:
            try:
                found = await self.core.class_access(class_id, self.authorization)
            except CoreUnavailable:
                raise _core_down() from None
            self._access[class_id] = found
        return self._access[class_id]

    async def class_role(self, class_id: uuid.UUID) -> str | None:
        access = await self.class_access(class_id)
        return access.role if access else None

    async def my_profile(self) -> list[float] | None:
        try:
            return await self.core.my_profile(self.authorization)
        except CoreUnavailable:
            raise _core_down() from None

    async def class_profile(self, class_id: uuid.UUID) -> ClassProfile | None:
        try:
            return await self.core.class_profile(class_id, self.authorization)
        except CoreUnavailable:
            raise _core_down() from None

    def group(self, course: Course, asked: int | None = None) -> int:
        """Whose formats the caller reads: a student those of their group, the teacher any.
        Uses what ``readable_course`` learnt about the caller, so it costs no call."""
        if len(course.groups) < 2:
            return 0
        if course.owner_id == self.id:
            return min(asked or 0, len(course.groups) - 1)
        access = self._access.get(course.class_id)
        return nearest_group(access.profile if access else None, course.groups)

    def intelligences(self, course: Course, asked: int | None = None) -> list[str]:
        if len(course.groups) < 2:
            return list(course.top_intelligences)
        return top_intelligences(course.groups[self.group(course, asked)])

    async def scores(self, course: Course) -> list[float]:
        """The caller's own profile, for what is written for them alone; else their group's."""
        access = self._access.get(course.class_id) if course.class_id else None
        own = access.profile if access else await self.my_profile()
        if own is not None:
            return own
        return course.groups[self.group(course)] if course.groups else list(DEFAULT_PROFILE)

    async def check_quiz(self, course: Course, level: DikwLevel) -> None:
        """Every level can be read; the quizzes of Knowledge and Wisdom open on mastery (F14).
        The teacher of a class course may preview them."""
        if level in (DikwLevel.DATA, DikwLevel.INFORMATION):
            return
        if course.class_id is not None and course.owner_id == self.id:
            return
        try:
            unlocked = await self.core.unlocked_levels(course.id, self.authorization)
        except CoreUnavailable:
            raise _core_down() from None
        if level not in unlocked:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "This quiz opens when you have passed the quizzes of the levels before it",
            )


CallerDep = Annotated[Caller, Depends()]


def _missing() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Course not found")


async def owned_course(course_id: uuid.UUID, caller: CallerDep, session: SessionDep) -> Course:
    course = await session.get(Course, course_id)
    if course is None or str(course.owner_id) != caller.principal.sub:
        raise _missing()
    return course


async def readable_course(course_id: uuid.UUID, caller: CallerDep, session: SessionDep) -> Course:
    course = await session.get(Course, course_id)
    if course is None:
        raise _missing()
    if str(course.owner_id) == caller.principal.sub:
        return course
    if course.class_id is None or await caller.class_role(course.class_id) is None:
        raise _missing()
    return course


OwnedCourse = Annotated[Course, Depends(owned_course)]
ReadableCourse = Annotated[Course, Depends(readable_course)]
