from typing import Annotated

from fastapi import APIRouter, Depends

from core_service.deps import require_api_key
from core_service.models import ApiKey
from core_service.schemas import ApiKeyOut

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


@router.get("/self", response_model=ApiKeyOut)
async def api_key_self(key: Annotated[ApiKey, Depends(require_api_key())]) -> ApiKey:
    """Lets a machine caller check that its key works (id, scopes, expiry)."""
    return key
