"""SQLAlchemy 2 models in the ``content`` schema (owned by content-service only).

``owner_id`` is the user id from the JWT ``sub``: no foreign key, since users live in core.
"""

import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    REAL,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "content"

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class CourseStatus(enum.StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class JobStatus(enum.StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Base(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA, naming_convention=NAMING)


def _ts(**kw: Any) -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), **kw)


class Course(Base):
    __tablename__ = "courses"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'processing', 'ready', 'failed')", name="status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    # Classroom-lite: the class this lesson is shared with (ids live in core-service).
    class_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default=CourseStatus.QUEUED)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mi_scores: Mapped[list[float]] = mapped_column(ARRAY(Float))
    top_intelligences: Mapped[list[str]] = mapped_column(ARRAY(String(32)))
    # Class lessons: the mean profile of each group of students (F17), the largest first, as the
    # class was at upload. Empty: everyone reads top_intelligences.
    groups: Mapped[list[list[float]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb"), default=list
    )
    # Which path produced the concepts: primary LLM, fallback LLM, or text analysis only.
    concept_source: Mapped[str | None] = mapped_column(String(16), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())
    updated_at: Mapped[datetime] = _ts(server_default=func.now(), onupdate=func.now())


class CourseFile(Base):
    """The uploaded PDF, kept in Postgres: no shared volume, survives restarts, works on kind."""

    __tablename__ = "course_files"

    course_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), primary_key=True
    )
    filename: Mapped[str] = mapped_column(String(255))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)


class FilePart(Base):
    """A piece of a ``CourseFile``: see ``files.py``."""

    __tablename__ = "file_parts"

    course_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("course_files.course_id", ondelete="CASCADE"), primary_key=True
    )
    n: Mapped[int] = mapped_column(Integer, primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("course_id", "ord", name="uq_chunks_course_id_ord"),
        CheckConstraint(
            "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')", name="dikw_level"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    course_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), index=True
    )
    ord: Mapped[int] = mapped_column(Integer)
    heading: Mapped[str | None] = mapped_column(String(300), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    token_estimate: Mapped[int] = mapped_column(Integer)
    # Cache key component for generated formats (week 3).
    chunk_hash: Mapped[str] = mapped_column(String(64), index=True)
    # Filled through inference-service; NULL while it is unavailable.
    embedding: Mapped[list[float] | None] = mapped_column(ARRAY(REAL), nullable=True)
    embedder: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dikw_level: Mapped[str | None] = mapped_column(String(16), nullable=True)


class Concept(Base):
    __tablename__ = "concepts"
    __table_args__ = (
        UniqueConstraint("course_id", "normalized_name", name="uq_concepts_course_id_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    course_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    normalized_name: Mapped[str] = mapped_column(String(200))
    definition: Mapped[str | None] = mapped_column(Text, nullable=True)
    first_chunk_ord: Mapped[int] = mapped_column(Integer)
    first_page: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)


class ConceptPrereq(Base):
    __tablename__ = "concept_prereqs"
    __table_args__ = (CheckConstraint("concept_id <> prerequisite_id", name="not_self"),)

    concept_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("concepts.id", ondelete="CASCADE"), primary_key=True
    )
    prerequisite_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("concepts.id", ondelete="CASCADE"), primary_key=True
    )


class Job(Base):
    """Postgres job queue row, claimed with SELECT ... FOR UPDATE SKIP LOCKED."""

    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'succeeded', 'failed')", name="status"),
        Index("ix_jobs_status_run_after", "status", "run_after"),
        Index(
            "ix_jobs_payload",
            "payload",
            postgresql_using="gin",
            postgresql_ops={"payload": "jsonb_path_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(32))
    owner_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    run_after: Mapped[datetime] = _ts(server_default=func.now())
    locked_at: Mapped[datetime | None] = _ts(nullable=True)
    locked_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())
    updated_at: Mapped[datetime] = _ts(server_default=func.now(), onupdate=func.now())
    finished_at: Mapped[datetime | None] = _ts(nullable=True)


class DikwLevel(enum.StrEnum):
    DATA = "data"
    INFORMATION = "information"
    KNOWLEDGE = "knowledge"
    WISDOM = "wisdom"


class Section(Base):
    """A unit of generation: consecutive chunks under one heading (~1.5k tokens)."""

    __tablename__ = "sections"
    __table_args__ = (UniqueConstraint("course_id", "ord"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    course_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), index=True
    )
    ord: Mapped[int] = mapped_column(Integer)
    heading: Mapped[str | None] = mapped_column(String(300), nullable=True)
    chunk_ords: Mapped[list[int]] = mapped_column(ARRAY(Integer))
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    token_estimate: Mapped[int] = mapped_column(Integer)
    # sha256 of the member chunk hashes: identical text in any course maps to the same cache rows.
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    # Hash of a nearly identical section whose formats are reused (cosine >= 0.97).
    reuse_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    @property
    def cache_hash(self) -> str:
        return self.reuse_hash or self.text_hash


class AdaptedOutput(Base):
    """Format cache (spec F09, section 9): one row per (section text, intelligence, level,
    prompt version). Shared across courses, so a re-upload costs no LLM tokens."""

    __tablename__ = "adapted_outputs"
    __table_args__ = (
        CheckConstraint(
            "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')", name="dikw_level"
        ),
    )

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    intelligence: Mapped[str] = mapped_column(String(32))
    dikw_level: Mapped[str] = mapped_column(String(16))
    prompt_version: Mapped[str] = mapped_column(String(16))
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    model: Mapped[str] = mapped_column(String(64))
    # Share of factual sentences supported by the section; NULL when unchecked or not factual.
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Still under the threshold after one regeneration: shown with a warning.
    flagged: Mapped[bool] = mapped_column(Boolean, server_default=false(), default=False)
    # By the local model, without hosted quota: readable, and replaced when there is some again.
    draft: Mapped[bool] = mapped_column(Boolean, server_default=false(), default=False)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class LLMCacheEntry(Base):
    """Validated-later raw LLM answers keyed by prompt hash (concept extraction)."""

    __tablename__ = "llm_cache"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    endpoint: Mapped[str] = mapped_column(String(16))
    model: Mapped[str] = mapped_column(String(64))
    response: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # Who uploaded the text it was made from, so it is erased with their account.
    owner_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class Quiz(Base):
    """Multiple-choice questions of one course and DIKW level: the practice quiz (F11), or the
    questions of an exam (F19), which only core-service can read."""

    __tablename__ = "quizzes"
    __table_args__ = (
        Index(
            "uq_quizzes_practice",
            "course_id",
            "dikw_level",
            unique=True,
            postgresql_where=text("exam_id IS NULL"),
        ),
        Index(
            "uq_quizzes_exam",
            "exam_id",
            "dikw_level",
            unique=True,
            postgresql_where=text("exam_id IS NOT NULL"),
        ),
        CheckConstraint(
            "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')", name="dikw_level"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    course_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("courses.id", ondelete="CASCADE"))
    dikw_level: Mapped[str] = mapped_column(String(16))
    # The exam's id in core-service; NULL for the practice quiz.
    exam_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    model: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"
    __table_args__ = (
        UniqueConstraint("quiz_id", "ord", name="uq_quiz_questions_quiz_id_ord"),
        CheckConstraint("correct BETWEEN 0 AND 3", name="correct"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    quiz_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("quizzes.id", ondelete="CASCADE"))
    ord: Mapped[int] = mapped_column(Integer)
    concept_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("concepts.id", ondelete="CASCADE"), index=True
    )
    stem: Mapped[str] = mapped_column(Text)
    options: Mapped[list[str]] = mapped_column(ARRAY(Text))
    correct: Mapped[int] = mapped_column(Integer)  # index in options; only core-service reads it
    explanation: Mapped[str] = mapped_column(Text)
    page: Mapped[int] = mapped_column(Integer)
