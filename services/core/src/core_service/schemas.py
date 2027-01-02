import uuid
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, EmailStr, Field, field_validator

from core_service.learning import NextStep
from core_service.models import ApiKeyScope
from prizma_common.inputs import PlainStr


class RegisterIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: PlainStr = Field(min_length=10, max_length=128)
    # Admins are never self-registered: they are created with `python -m core_service.cli`.
    role: Literal["teacher", "student"]

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: PlainStr = Field(min_length=1, max_length=128)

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

    name: PlainStr = Field(min_length=1, max_length=100)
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

    password: PlainStr = Field(min_length=1, max_length=128)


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

    name: PlainStr = Field(min_length=1, max_length=100)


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
    my_scores: list[float] | None = None  # a student's own profile: content-service routes on it


class ClassGroup(BaseModel):
    scores: list[float]
    members: list[uuid.UUID]


class ClassProfileOut(BaseModel):
    class_id: uuid.UUID
    scores: list[float]
    members: int
    profiles: int  # members who took the MI test
    groups: list[ClassGroup]  # the largest first; one when the class does not split


class CellOut(BaseModel):
    """One concept at one level, over the students who answered it."""

    mastery: float
    students: int


class ConceptRow(BaseModel):
    concept_id: uuid.UUID
    concept: str
    levels: dict[Level, CellOut]


class StudentRow(BaseModel):
    id: uuid.UUID
    email: str
    status: Literal["not_started", "behind", "on_track"]
    mastery: float | None
    answered: int
    last_answer: datetime | None
    mastered: list[Level]
    weakest: str | None  # the concept to help them with


class ClassMasteryOut(BaseModel):
    course_id: uuid.UUID
    title: str
    concepts: list[ConceptRow]
    students: list[StudentRow]  # those who need help first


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


class OpenAnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    quiz_id: uuid.UUID
    question_id: uuid.UUID
    answer: PlainStr = Field(min_length=1, max_length=1500)


class OpenAnswerOut(BaseModel):
    grade: Literal["wrong", "partial", "right"]
    reference: str
    missing: list[str]  # words of the reference the answer does without
    page: int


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


# --- exams -----------------------------------------------------------------------------------


class ExamIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    course_id: uuid.UUID
    title: PlainStr = Field(min_length=1, max_length=200)
    levels: list[Level] = Field(min_length=1, max_length=4)


class PublishIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    due_at: AwareDatetime
    dropped: list[uuid.UUID] = Field(default=[], max_length=48)  # questions left out


class ExamAnswersIn(BaseModel):
    """A question left out is left blank, and counts as wrong."""

    model_config = ConfigDict(extra="forbid")

    answers: list[AnswerIn] = Field(max_length=48)


ExamStatus = Literal[
    "draft",  # the teacher is preparing it
    "open",
    "submitted",  # by this student; the results come after the deadline
    "closed",
]


class ExamOut(BaseModel):
    id: uuid.UUID
    class_id: uuid.UUID
    course_id: uuid.UUID
    title: str
    levels: list[Level]
    status: ExamStatus
    due_at: datetime | None
    total: int
    score: int | None = None  # the student's own, after the deadline
    submissions: int | None = None  # teacher only


class ExamQuestionOut(BaseModel):
    id: uuid.UUID
    level: Level
    concept: str
    stem: str
    options: list[str]
    # Teacher, or after the deadline.
    correct: int | None = None
    explanation: str | None = None
    page: int | None = None
    choice: int | None = None  # the student's own, after the deadline
    right: int | None = None  # teacher: how many students had it right


class ExamResult(BaseModel):
    user_id: uuid.UUID
    email: str
    score: int
    submitted_at: datetime


class ExamDetail(ExamOut):
    writing: Literal["writing", "ready", "failed"] = "ready"  # the questions of a draft
    questions: list[ExamQuestionOut]
    results: list[ExamResult] | None = None  # teacher only


class OutcomeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    prediction_id: str
    label: str
    created_at: datetime
