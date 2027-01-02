"""Who may read a course: its owner, and the members of the class it is shared with.

Anything else is reported as missing, not forbidden (BOLA, OWASP API #1).
"""

import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from content_service.core_client import CoreClient, CoreUnavailable
from content_service.db import SessionDep
from content_service.models import Course, DikwLevel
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

    @property
    def id(self) -> uuid.UUID:
        return uuid.UUID(self.principal.sub)

    async def class_role(self, class_id: uuid.UUID) -> str | None:
        try:
            return await self.core.class_role(class_id, self.authorization)
        except CoreUnavailable:
            raise _core_down() from None

    async def profile(self, class_id: uuid.UUID | None) -> list[float] | None:
        """The class average for a class lesson, otherwise the caller's own MI profile."""
        try:
            if class_id is not None:
                return await self.core.class_profile(class_id, self.authorization)
            return await self.core.my_profile(self.authorization)
        except CoreUnavailable:
            raise _core_down() from None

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
