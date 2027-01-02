import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status

from core_service.db import SessionDep
from core_service.deps import CurrentUser, SettingsDep
from core_service.models import ApiKey, Role, User
from core_service.schemas import ApiKeyCreated, ApiKeyIn
from core_service.security import new_api_key, sha256_hex

router = APIRouter(prefix="/admin", tags=["admin"])


async def _admin(user: CurrentUser) -> User:
    """By the account, not by the token: a former admin stops being one at once."""
    if user.role != Role.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role")
    return user


Admin = Annotated[User, Depends(_admin)]


@router.post("/api-keys", status_code=status.HTTP_201_CREATED, response_model=ApiKeyCreated)
async def create_api_key(
    body: ApiKeyIn, admin: Admin, session: SessionDep, settings: SettingsDep
) -> ApiKeyCreated:
    raw = new_api_key(settings.api_key_env)
    key = ApiKey(
        id=uuid.uuid4(),
        name=body.name,
        key_hash=sha256_hex(raw),
        prefix=raw[: len(f"pk_{settings.api_key_env}_") + 6],
        scopes=sorted({s.value for s in body.scopes}),
        expires_at=datetime.now(UTC) + timedelta(days=body.expires_in_days),
        created_by=admin.id,
    )
    session.add(key)
    await session.commit()
    return ApiKeyCreated(
        id=key.id,
        name=key.name,
        prefix=key.prefix,
        scopes=key.scopes,
        expires_at=key.expires_at,
        key=raw,
    )


@router.delete("/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_api_key(key_id: uuid.UUID, admin: Admin, session: SessionDep) -> Response:
    key = await session.get(ApiKey, key_id)
    if key is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "API key not found")
    if key.revoked_at is None:
        key.revoked_at = datetime.now(UTC)
        await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
