from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select

from core_service.db import SessionDep
from core_service.deps import require_api_key
from core_service.models import ApiKey, ApiKeyScope
from core_service.schemas import ActiveKeyOut, ApiKeyOut

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


@router.get("/self", response_model=ApiKeyOut)
async def api_key_self(key: Annotated[ApiKey, Depends(require_api_key())]) -> ApiKey:
    """Lets a machine caller check that its key works (id, scopes, expiry)."""
    return key


@router.get(
    "/active",
    response_model=list[ActiveKeyOut],
    dependencies=[Depends(require_api_key(ApiKeyScope.KEYS_READ))],
)
async def active_api_keys(session: SessionDep) -> list[ApiKey]:
    """Hashes of the usable keys. inference-service polls this every 60 s (spec section 5)."""
    rows = await session.scalars(
        select(ApiKey)
        .where(ApiKey.revoked_at.is_(None), ApiKey.expires_at > datetime.now(UTC))
        .order_by(ApiKey.created_at)
    )
    return list(rows)
