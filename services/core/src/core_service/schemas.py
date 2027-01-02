import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from core_service.learning import NextStep
from core_service.models import ApiKeyScope


class RegisterIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    # Admins are never self-registered: they are created with `python -m core_service.cli`.
    role: Literal["teacher", "student"]

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 (OAuth2 token type, not a secret)
    expires_in: int


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    role: str
    created_at: datetime


class ApiKeyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    scopes: list[ApiKeyScope] = Field(min_length=1)
    expires_in_days: int = Field(default=90, ge=1, le=365)


class ApiKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    prefix: str
    scopes: list[str]
    expires_at: datetime


class ActiveKeyOut(BaseModel):
    """What inference-service needs to check a key offline: never the key itself."""

    model_config = ConfigDict(from_attributes=True)

    name: str
    key_hash: str
    scopes: list[str]
    expires_at: datetime


class ApiKeyCreated(ApiKeyOut):
    key: str = Field(description="Shown once; only its SHA-256 hash is stored.")


Level = Literal["data", "information", "knowledge", "wisdom"]


class DeleteAccountIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str = Field(min_length=1, max_length=128)


# --- MI test ---------------------------------------------------------------------------------


class MIItem(BaseModel):
    id: str
    text: str


class MITestOut(BaseModel):
    version: str
    items: list[MIItem]


class MIAnswersIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: dict[str, int] = Field(max_length=100)


class IntelligenceScore(BaseModel):
    intelligence: str
    score: float


class MIProfileOut(BaseModel):
    scores: list[IntelligenceScore]  # in the fixed order content-service expects
    top: list[str]
    updated_at: datetime


# --- classes ---------------------------------------------------------------------------------


class ClassIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)


class JoinIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=8, max_length=12)

    @field_validator("code")
    @classmethod
    def normalize_code(cls, value: str) -> str:
        return value.replace("-", "").replace(" ", "").upper()


class MemberOut(BaseModel):
    id: uuid.UUID
    email: str
    joined_at: datetime
    has_profile: bool


class ClassOut(BaseModel):
    id: uuid.UUID
    name: str
    is_teacher: bool
    member_count: int
    join_code: str | None = None  # teacher only
    created_at: datetime


class ClassDetail(ClassOut):
    members: list[MemberOut] | None = None  # teacher only


class ClassProfileOut(BaseModel):
    class_id: uuid.UUID
    scores: list[float]
    members: int
    profiles: int  # members who took the MI test


# --- learning loop ---------------------------------------------------------------------------


class AnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: uuid.UUID
    choice: int = Field(ge=0, le=3)


class AttemptIn(BaseModel):
    """A whole quiz, or (``review``) every question of the concepts being reviewed."""

    model_config = ConfigDict(extra="forbid")

    quiz_id: uuid.UUID
    mode: Literal["quiz", "review"] = "quiz"
    answers: list[AnswerIn] = Field(min_length=1, max_length=40)


class AnswerOut(BaseModel):
    question_id: uuid.UUID
    correct: bool
    page: int
    # Only after a right answer: a wrong one sends the learner back to the page instead.
    explanation: str | None


class ConceptMastery(BaseModel):
    concept_id: uuid.UUID
    concept: str
    mastery: float
    next_step: NextStep


class LevelResult(BaseModel):
    level: Level
    mastery: float
    next_step: NextStep


class AttemptOut(BaseModel):
    submission_id: uuid.UUID
    course_id: uuid.UUID
    score: int
    total: int
    answers: list[AnswerOut]
    concepts: list[ConceptMastery]
    level: LevelResult
    unlocked_level: Level | None  # the level this attempt just opened
    model_version: str


class LevelState(BaseModel):
    level: Level
    unlocked: bool
    mastered: bool
    mastery: float | None  # null before the first quiz
    next_step: NextStep | None
    concepts: list[ConceptMastery]


class CourseProgress(BaseModel):
    course_id: uuid.UUID
    answered: int
    correct: int
    levels: list[LevelState]


class ReviewOut(BaseModel):
    course_id: uuid.UUID
    quiz_id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    level: Level
    mastery: float
    box: int
    due_at: datetime


class OutcomeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    prediction_id: str
    label: str
    created_at: datetime
