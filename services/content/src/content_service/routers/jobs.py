import uuid

from fastapi import APIRouter, HTTPException, status

from content_service.db import SessionDep
from content_service.models import Job
from content_service.schemas import JobOut
from prizma_common.auth import CurrentPrincipal

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobOut)
async def get_job(job_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep) -> Job:
    job = await session.get(Job, job_id)
    if job is None or str(job.owner_id) != principal.sub:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job
