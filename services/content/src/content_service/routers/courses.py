import json
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import func, select

from content_service import jobqueue
from content_service.config import ContentSettings
from content_service.db import SessionDep
from content_service.models import (
    Chunk,
    Concept,
    ConceptPrereq,
    Course,
    CourseFile,
    CourseStatus,
)
from content_service.pipeline.pdf import looks_like_pdf
from content_service.pipeline.routing import (
    DEFAULT_PROFILE,
    InvalidProfile,
    top_intelligences,
    validate_profile,
)
from content_service.processing import JOB_KIND
from content_service.schemas import ChunkOut, ConceptOut, CourseCreated, CourseDetail, CourseOut
from prizma_common.auth import CurrentPrincipal, Principal, require_role

router = APIRouter(prefix="/courses", tags=["courses"])

Uploader = Annotated[Principal, Depends(require_role("teacher", "student"))]
PDF_TYPES = {"application/pdf", "application/x-pdf"}
READ_BLOCK = 1024 * 1024


def get_settings_dep(request: Request) -> ContentSettings:
    return request.app.state.settings


SettingsDep = Annotated[ContentSettings, Depends(get_settings_dep)]


async def owned_course(course_id: uuid.UUID, principal: Principal, session) -> Course:
    """Ownership check (BOLA): another user's course is reported as missing, not forbidden."""
    course = await session.get(Course, course_id)
    if course is None or str(course.owner_id) != principal.sub:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found")
    return course


def _parse_scores(raw: str | None) -> list[float]:
    if raw is None or not raw.strip():
        return list(DEFAULT_PROFILE)
    try:
        value = json.loads(raw)
        if not isinstance(value, list):
            raise InvalidProfile("mi_scores must be a JSON array")
        return validate_profile(value)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"mi_scores: {exc}") from None


async def _read_capped(upload: UploadFile, limit: int) -> bytes:
    data = bytearray()
    while block := await upload.read(READ_BLOCK):
        data += block
        if len(data) > limit:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"PDF larger than {limit // (1024 * 1024)} MB",
            )
    return bytes(data)


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=CourseCreated)
async def upload_course(
    principal: Uploader,
    session: SessionDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="Course PDF, at most 20 MB / 80 pages")],
    title: Annotated[str | None, Form(max_length=200)] = None,
    mi_scores: Annotated[str | None, Form(description="JSON array of 9 scores in [0, 1]")] = None,
) -> CourseCreated:
    since = datetime.now(UTC) - timedelta(days=1)
    recent = await session.scalar(
        select(func.count())
        .select_from(Course)
        .where(Course.owner_id == uuid.UUID(principal.sub), Course.created_at >= since)
    )
    if (recent or 0) >= settings.max_courses_per_day:
        # Protects the free LLM daily budget (spec risk table: daily lesson quota per user).
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Daily limit of {settings.max_courses_per_day} courses reached",
            headers={"Retry-After": "3600"},
        )
    if (file.content_type or "").split(";")[0].strip().lower() not in PDF_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files are accepted")
    scores = _parse_scores(mi_scores)
    data = await _read_capped(file, settings.max_upload_bytes)
    if not data or not looks_like_pdf(data):
        # The declared MIME type is client-controlled; the magic bytes are what count.
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File is not a PDF")

    filename = PurePath((file.filename or "course.pdf").replace("\\", "/")).name[:255]
    course = Course(
        id=uuid.uuid4(),
        owner_id=uuid.UUID(principal.sub),
        title=(title or PurePath(filename).stem or "Untitled course").strip()[:200],
        status=CourseStatus.QUEUED,
        mi_scores=scores,
        top_intelligences=top_intelligences(scores),
    )
    session.add(course)
    session.add(
        CourseFile(
            course_id=course.id,
            filename=filename,
            size_bytes=len(data),
            sha256=sha256(data).hexdigest(),
            data=data,
        )
    )
    job = jobqueue.enqueue(
        session,
        JOB_KIND,
        course.owner_id,
        {"course_id": str(course.id)},
        max_attempts=settings.job_max_attempts,
    )
    await session.commit()
    return CourseCreated(course_id=course.id, job_id=job.id, status=course.status)


@router.get("", response_model=list[CourseOut])
async def list_courses(principal: CurrentPrincipal, session: SessionDep) -> list[Course]:
    rows = await session.scalars(
        select(Course)
        .where(Course.owner_id == uuid.UUID(principal.sub))
        .order_by(Course.created_at.desc())
        .limit(100)
    )
    return list(rows)


@router.get("/{course_id}", response_model=CourseDetail)
async def get_course(
    course_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep
) -> CourseDetail:
    course = await owned_course(course_id, principal, session)
    chunks = await session.scalar(select(func.count()).where(Chunk.course_id == course_id))
    concepts = await session.scalar(select(func.count()).where(Concept.course_id == course_id))
    return CourseDetail(
        **CourseOut.model_validate(course).model_dump(),
        mi_scores=course.mi_scores,
        chunk_count=chunks or 0,
        concept_count=concepts or 0,
    )


@router.get("/{course_id}/chunks", response_model=list[ChunkOut])
async def list_chunks(
    course_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep
) -> list[Chunk]:
    await owned_course(course_id, principal, session)
    rows = await session.scalars(
        select(Chunk).where(Chunk.course_id == course_id).order_by(Chunk.ord)
    )
    return list(rows)


@router.get("/{course_id}/concepts", response_model=list[ConceptOut])
async def list_concepts(
    course_id: uuid.UUID, principal: CurrentPrincipal, session: SessionDep
) -> list[ConceptOut]:
    await owned_course(course_id, principal, session)
    concepts = list(
        await session.scalars(
            select(Concept)
            .where(Concept.course_id == course_id)
            .order_by(Concept.score.desc(), Concept.first_chunk_ord)
        )
    )
    names = {c.id: c.name for c in concepts}
    prereqs: dict[uuid.UUID, list[uuid.UUID]] = defaultdict(list)
    if concepts:
        edges = await session.execute(
            select(ConceptPrereq.concept_id, ConceptPrereq.prerequisite_id).where(
                ConceptPrereq.concept_id.in_(names)
            )
        )
        for concept_id, prereq_id in edges:
            prereqs[concept_id].append(prereq_id)
    return [
        ConceptOut(
            id=c.id,
            name=c.name,
            definition=c.definition,
            first_page=c.first_page,
            score=c.score,
            prerequisites=[{"id": p, "name": names[p]} for p in prereqs[c.id] if p in names],
        )
        for c in concepts
    ]
