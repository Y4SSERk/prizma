"""SQLAlchemy 2 models in the ``core`` schema (owned by core-service only)."""

import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    String,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "core"

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Role(enum.StrEnum):
    TEACHER = "teacher"
    STUDENT = "student"
    ADMIN = "admin"


class ApiKeyScope(enum.StrEnum):
    PREDICT_READ = "predict:read"
    MODELS_ADMIN = "models:admin"
    KEYS_READ = "keys:read"  # services that check keys: list the active key hashes
    QUIZ_READ = "quiz:read"  # core-service only: quiz answers from content-service
    EXAMS_WRITE = "exams:write"  # core-service only: have exam questions written
    OWNERS_DELETE = "owners:delete"  # core-service only: erase a deleted account's courses
    OUTCOMES_READ = "outcomes:read"  # monitoring: what really happened after a prediction


class Base(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA, naming_convention=NAMING)


def _ts(**kw: object) -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), **kw)  # type: ignore[arg-type]


class User(Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role IN ('teacher', 'student', 'admin')", name="role"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    family_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    expires_at: Mapped[datetime] = _ts()
    revoked_at: Mapped[datetime | None] = _ts(nullable=True)
    replaced_by_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    prefix: Mapped[str] = mapped_column(String(32))
    scopes: Mapped[list[str]] = mapped_column(ARRAY(String(32)))
    expires_at: Mapped[datetime] = _ts()
    revoked_at: Mapped[datetime | None] = _ts(nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = _ts(server_default=func.now())


def _owner(**kw: object) -> Mapped[uuid.UUID]:
    """Every learner row goes away with its account (spec section 3, privacy)."""
    return mapped_column(ForeignKey("users.id", ondelete="CASCADE"), **kw)  # type: ignore[arg-type]


LEVEL_CHECK = "dikw_level IN ('data', 'information', 'knowledge', 'wisdom')"


class MIProfile(Base):
    __tablename__ = "mi_profiles"

    user_id: Mapped[uuid.UUID] = _owner(primary_key=True)
    scores: Mapped[list[float]] = mapped_column(ARRAY(Float))
    answers: Mapped[dict[str, int]] = mapped_column(JSONB)  # for Cronbach's alpha
    updated_at: Mapped[datetime] = _ts(server_default=func.now(), onupdate=func.now())


class Classroom(Base):
    __tablename__ = "classes"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    teacher_id: Mapped[uuid.UUID] = _owner(index=True)
    name: Mapped[str] = mapped_column(String(100))
    join_code: Mapped[str] = mapped_column(String(8), unique=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class Membership(Base):
    __tablename__ = "memberships"

    class_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("classes.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = _owner(primary_key=True, index=True)
    joined_at: Mapped[datetime] = _ts(server_default=func.now())


class Attempt(Base):
    """One answered question. ``seq`` gives the exact order knowledge tracing replays.

    Course, quiz and concept ids belong to content-service: no foreign keys across schemas.
    """

    __tablename__ = "attempts"
    __table_args__ = (
        CheckConstraint(LEVEL_CHECK, name="dikw_level"),
        Index("ix_attempts_user_id_seq", "user_id", "seq"),
        Index("ix_attempts_concept_id", "concept_id"),
    )

    seq: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[uuid.UUID] = _owner()
    submission_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    course_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    quiz_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    question_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    concept_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    dikw_level: Mapped[str] = mapped_column(String(16))
    choice: Mapped[int] = mapped_column(Integer)
    correct: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class Mastery(Base):
    """Latest mastery probability of one concept at one DIKW level, with its review card."""

    __tablename__ = "mastery"
    __table_args__ = (
        CheckConstraint(LEVEL_CHECK, name="dikw_level"),
        CheckConstraint("p >= 0 AND p <= 1", name="p"),
        CheckConstraint("box BETWEEN 1 AND 4", name="box"),
        Index("ix_mastery_user_id_due_at", "user_id", "due_at"),
        Index("ix_mastery_course_id", "course_id"),
    )

    user_id: Mapped[uuid.UUID] = _owner(primary_key=True)
    concept_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    dikw_level: Mapped[str] = mapped_column(String(16), primary_key=True)
    course_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    quiz_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    concept: Mapped[str] = mapped_column(String(200))
    p: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(32))
    prediction_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    box: Mapped[int] = mapped_column(Integer)
    due_at: Mapped[datetime] = _ts()
    updated_at: Mapped[datetime] = _ts(server_default=func.now(), onupdate=func.now())


class LevelMastered(Base):
    """A level reached the 0.85 threshold once. It stays open even if mastery drops later."""

    __tablename__ = "levels_mastered"
    __table_args__ = (CheckConstraint(LEVEL_CHECK, name="dikw_level"),)

    user_id: Mapped[uuid.UUID] = _owner(primary_key=True)
    course_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    dikw_level: Mapped[str] = mapped_column(String(16), primary_key=True)
    mastered_at: Mapped[datetime] = _ts(server_default=func.now())


class Exam(Base):
    """An exam of one class on one of its lessons (F19). A draft until it has a deadline.

    ``questions`` is copied from content-service, answers included, when it is published: a class
    sitting an exam then depends on this service only, and nothing can change under it.
    """

    __tablename__ = "exams"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    class_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("classes.id", ondelete="CASCADE"), index=True
    )
    course_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    title: Mapped[str] = mapped_column(String(200))
    levels: Mapped[list[str]] = mapped_column(ARRAY(String(16)))
    questions: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    due_at: Mapped[datetime | None] = _ts(nullable=True)
    created_at: Mapped[datetime] = _ts(server_default=func.now())


class ExamSubmission(Base):
    """One per student and exam: the primary key is what makes it a single attempt."""

    __tablename__ = "exam_submissions"

    exam_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("exams.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = _owner(primary_key=True, index=True)
    score: Mapped[int] = mapped_column(Integer)
    answers: Mapped[dict[str, int]] = mapped_column(JSONB)  # question id -> choice; blanks absent
    submitted_at: Mapped[datetime] = _ts(server_default=func.now())


class PredictionOutcome(Base):
    """Delayed label of a mastery prediction: the learner's next answer on that concept.

    Holds no user id, so it is anonymous and survives account deletion.
    """

    __tablename__ = "prediction_outcomes"

    prediction_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = _ts(server_default=func.now(), index=True)
