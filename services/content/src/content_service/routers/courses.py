import json
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import PurePath
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from content_service import files, jobqueue
from content_service.access import CallerDep, OwnedCourse, ReadableCourse
from content_service.config import ContentSettings
from content_service.db import SessionDep
from content_service.erase import erase_courses
from content_service.jobqueue import PROCESS_KIND
from content_service.models import (
    Chunk,
    Concept,
    ConceptPrereq,
    Course,
    CourseStatus,
    Job,
)
from content_service.pipeline.pdf import looks_like_pdf
from content_service.pipeline.routing import (
    DEFAULT_PROFILE,
    InvalidProfile,
    top_intelligences,
    validate_profile,
)
from content_service.schemas import ChunkOut, ConceptOut, CourseCreated, CourseDetail, CourseOut
from content_service.uploads import UPLOADERS, UploadRoute
from prizma_common.auth import Principal, require_role
from prizma_common.inputs import Storable

router = APIRouter(prefix="/courses", tags=["courses"])
upload_router = APIRouter(prefix="/courses", tags=["courses"], route_class=UploadRoute)

Uploader = Annotated[Principal, Depends(require_role(*UPLOADERS))]
# Some browsers do not know the type of a downloaded file; its first bytes decide anyway.
PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}


def get_settings_dep(request: Request) -> ContentSettings:
    return request.app.state.settings


SettingsDep = Annotated[ContentSettings, Depends(get_settings_dep)]


def _parse_scores(raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = json.loads(raw)
        if not isinstance(value, list):
            raise InvalidProfile("mi_scores must be a JSON array")
        return validate_profile(value)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"mi_scores: {exc}") from None


async def _check_file(upload: UploadFile, limit: int) -> None:
    """Its size is known once it is received; its first bytes say what it is."""
    if (upload.size or 0) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"PDF larger than {limit // (1024 * 1024)} MB"
        )
    if not looks_like_pdf(await upload.read(64 * 1024)):
        # The declared MIME type is client-controlled; the magic bytes are what count.
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File is not a PDF")


@upload_router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=CourseCreated)
async def upload_course(
    principal: Uploader,
    caller: CallerDep,
    session: SessionDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="Course PDF, at most 50 MB / 600 pages")],
    title: Annotated[str | None, Form(max_length=200), Storable] = None,
    mi_scores: Annotated[
        str | None,
        Form(
            max_length=400,
            description="JSON array of 9 scores in [0, 1]; default: your MI test, or the class's",
        ),
    ] = None,
    class_id: Annotated[
        uuid.UUID | None, Form(description="Share the lesson with this class (its teacher only)")
    ] = None,
) -> CourseCreated:
    # Either way core says that the account still exists: a token outlives it by up to 15 minutes.
    own = None
    if class_id is None:
        own = await caller.my_profile()
    elif await caller.class_role(class_id) != "teacher":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Class not found")
    since = datetime.now(UTC) - timedelta(days=1)
    recent = await session.scalar(
        select(func.count())  # jobs, as they stay when the course is deleted
        .select_from(Job)
        .where(
            Job.owner_id == uuid.UUID(principal.sub),
            Job.kind == PROCESS_KIND,
            Job.created_at >= since,
        )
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
    await _check_file(file, settings.max_upload_bytes)

    groups: list[list[float]] = []
    if scores is None and class_id is not None:
        found = await caller.class_profile(class_id)
        if found is not None:
            scores = validate_profile(found.scores)
            if len(found.groups) > 1:
                groups = [validate_profile(g) for g in found.groups]
    elif scores is None:
        scores = validate_profile(own) if own else None
    if scores is None:
        scores = list(DEFAULT_PROFILE)
    sent_name = (file.filename or "course.pdf").replace("\\", "/").replace("\x00", "")
    filename = PurePath(sent_name).name[:255]
    course = Course(
        id=uuid.uuid4(),
        owner_id=uuid.UUID(principal.sub),
        class_id=class_id,
        title=(title or PurePath(filename).stem or "Untitled course").strip()[:200],
        status=CourseStatus.QUEUED,
        mi_scores=scores,
        top_intelligences=top_intelligences(groups[0] if groups else scores),
        groups=groups,
    )
    session.add(course)
    await session.flush()
    await files.save(session, course.id, filename, file)
    job = jobqueue.enqueue(
        session,
        PROCESS_KIND,
        course.owner_id,
        {"course_id": str(course.id)},
        max_attempts=settings.job_max_attempts,
    )
    await session.commit()
    return CourseCreated(course_id=course.id, job_id=job.id, status=course.status)


def _course_out(course: Course, caller: CallerDep) -> CourseOut:
    """With the formats this reader gets, which depend on their group."""
    out = CourseOut.model_validate(course)
    out.top_intelligences = caller.intelligences(course)
    return out


@router.get("", response_model=list[CourseOut])
async def list_courses(
    caller: CallerDep,
    session: SessionDep,
    class_id: Annotated[uuid.UUID | None, Query(description="Only this class's lessons")] = None,
) -> list[CourseOut]:
    """The caller's own courses, or the lessons shared with one of their classes."""
    query = select(Course).order_by(Course.created_at.desc()).limit(100)
    if class_id is None:
        query = query.where(Course.owner_id == caller.id)
    elif await caller.class_role(class_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Class not found")
    else:
        query = query.where(Course.class_id == class_id)
    return [_course_out(course, caller) for course in await session.scalars(query)]


@router.delete("/{course_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_course(course: OwnedCourse, session: SessionDep) -> Response:
    await erase_courses(session, Course.id == course.id)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{course_id}", response_model=CourseDetail)
async def get_course(
    course: ReadableCourse, caller: CallerDep, session: SessionDep
) -> CourseDetail:
    course_id = course.id
    chunks = await session.scalar(select(func.count()).where(Chunk.course_id == course_id))
    concepts = await session.scalar(select(func.count()).where(Concept.course_id == course_id))
    return CourseDetail(
        **_course_out(course, caller).model_dump(),
        groups=[top_intelligences(g) for g in course.groups],
        mi_scores=course.mi_scores,
        chunk_count=chunks or 0,
        concept_count=concepts or 0,
    )


@router.get("/{course_id}/chunks", response_model=list[ChunkOut])
async def list_chunks(course: ReadableCourse, session: SessionDep) -> list[Chunk]:
    course_id = course.id
    rows = await session.scalars(
        select(Chunk).where(Chunk.course_id == course_id).order_by(Chunk.ord)
    )
    return list(rows)


@router.get("/{course_id}/concepts", response_model=list[ConceptOut])
async def list_concepts(course: ReadableCourse, session: SessionDep) -> list[ConceptOut]:
    course_id = course.id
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


@router.get("/{course_id}/events", response_class=StreamingResponse)
async def course_events(
    course: ReadableCourse, caller: CallerDep, session: SessionDep, request: Request
) -> StreamingResponse:
    """Server-sent events: one ``change`` each time something new can be read in this course."""
    course_id = course.id
    await session.close()  # a page may listen for minutes: do not keep a connection for it
    stream = request.app.state.changes.stream(
        course_id, caller.id, request.app.state.settings.events_max_seconds
    )
    return StreamingResponse(
        stream, media_type="text/event-stream", headers={"Cache-Control": "no-store"}
    )
