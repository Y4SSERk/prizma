import uuid

from fastapi import APIRouter, HTTPException, Response, status

from core_service.clients import ServiceUnavailable
from core_service.db import SessionDep
from core_service.deps import CurrentUser, SettingsDep
from core_service.models import Role, User
from core_service.routers.auth import clear_refresh_cookie
from core_service.routers.learning import ClientsDep
from core_service.schemas import DeleteAccountIn, UserOut
from core_service.security import verify_password
from prizma_common.auth import CurrentPrincipal

router = APIRouter(prefix="/users", tags=["users"])


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(
    body: DeleteAccountIn,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
    clients: ClientsDep,
) -> Response:
    """Erase the account and everything tied to it, in both services.

    Courses go first: if content-service is down nothing is deleted, so no orphans are left.
    """
    if not verify_password(user.password_hash, body.password):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Wrong password")
    try:
        await clients.erase_owner(user.id)
    except ServiceUnavailable:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Could not delete the courses, try again shortly"
        ) from None
    await session.delete(user)
    await session.commit()
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_refresh_cookie(response, settings)
    return response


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
