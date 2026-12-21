import uuid

from fastapi import APIRouter, HTTPException, status

from core_service.db import SessionDep
from core_service.models import Role, User
from core_service.schemas import UserOut
from prizma_common.auth import CurrentPrincipal

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/{user_id}", response_model=UserOut)
async def get_user(user_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep) -> User:
    # Ownership check (BOLA, OWASP API #1): only the user themself or an admin.
    # Non-admins get 403 before any lookup, so they cannot probe which ids exist.
    if principal.role != Role.ADMIN and principal.sub != str(user_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not allowed")
    user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    return user
