from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from content_service.db import SessionDep

router = APIRouter(tags=["ops"])


@router.get("/health")
async def health(session: SessionDep) -> JSONResponse:
    try:
        await session.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse({"status": "unavailable", "db": "down"}, status_code=503)
    return JSONResponse({"status": "ok", "db": "up"})
