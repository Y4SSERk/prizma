import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from content_service.models import DikwLevel, Job, JobStatus


class CourseCreated(BaseModel):
    course_id: uuid.UUID
    job_id: uuid.UUID
    status: str


class CourseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    class_id: uuid.UUID | None
    title: str
    status: str
    page_count: int | None
    top_intelligences: list[str]
    concept_source: str | None
    error: str | None
    created_at: datetime


class CourseDetail(CourseOut):
    groups: list[list[str]]  # the formats of each class group; empty: one for everybody
    mi_scores: list[float]
    chunk_count: int
    concept_count: int


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ord: int
    heading: str | None
    text: str
    page_start: int
    page_end: int
    token_estimate: int


class PrereqRef(BaseModel):
    id: uuid.UUID
    name: str


class ConceptOut(BaseModel):
    id: uuid.UUID
    name: str
    definition: str | None
    first_page: int
    score: float
    prerequisites: list[PrereqRef]


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None
    result: dict[str, Any] | None
    created_at: datetime
    finished_at: datetime | None


class FormatOut(BaseModel):
    intelligence: str
    title: str
    blocks: list[dict[str, Any]]
    source_chunks: list[int]
    # Share of factual sentences the section supports; null when unchecked or not factual.
    faithfulness: float | None = None
    flagged: bool = False  # too many unsupported sentences: show a warning
    draft: bool = False  # by the local model; a better version follows


class SectionRef(BaseModel):
    ord: int
    heading: str | None
    page_start: int
    page_end: int


class SectionLevelOut(SectionRef):
    formats: list[FormatOut]


class LevelProgress(BaseModel):
    ready_sections: int
    total_sections: int
    job_id: uuid.UUID | None


class LessonOverview(BaseModel):
    course_id: uuid.UUID
    title: str
    status: str
    intelligences: list[str]
    sections: list[SectionRef]
    levels: dict[str, LevelProgress]


class LevelOut(BaseModel):
    course_id: uuid.UUID
    level: str
    # complete: every section has its formats; ready: the section asked for and the next two have;
    # generating: a job is writing some of those; pending: the course is still being analysed.
    status: str
    intelligences: list[str]
    ready_sections: int
    total_sections: int
    job_ids: list[uuid.UUID]  # writing sections around the one asked for
    sections: list[SectionLevelOut]
    waits_until: datetime | None = None  # the free LLM quota is used up: writing goes on then


class ExplanationOut(BaseModel):
    status: str  # ready, generating or failed
    course_id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    level: str
    intelligence: str
    ways: int  # how many other formats there are to ask for
    format: FormatOut | None = None
    waits_until: datetime | None = None


def waits_until(jobs: Sequence[Job]) -> datetime | None:
    """When the first of these jobs starts again, if all of them were put off."""
    if not jobs or any(j.status != JobStatus.QUEUED for j in jobs):
        return None
    soonest = min(j.run_after for j in jobs)
    return soonest if soonest > datetime.now(UTC) + timedelta(seconds=10) else None


class QuestionOut(BaseModel):
    """Never holds the right answer: only core-service gets it, to grade."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    stem: str
    options: list[str]


class QuizOut(BaseModel):
    # ready; generating: poll again; failed: generation gave up, asking again later retries it.
    status: str
    course_id: uuid.UUID
    level: str
    quiz_id: uuid.UUID | None = None
    job_id: uuid.UUID | None = None
    questions: list[QuestionOut] = []
    waits_until: datetime | None = None


class ConceptRef(BaseModel):
    id: uuid.UUID
    name: str


class QuestionKey(BaseModel):
    id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    correct: int
    explanation: str
    page: int


class CourseKey(BaseModel):
    """What core-service needs to know of a course: whose class it is for, what it asks about."""

    id: uuid.UUID
    title: str
    status: str
    class_id: uuid.UUID | None
    concepts: list[ConceptRef]


class ExamIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exam_id: uuid.UUID
    course_id: uuid.UUID
    class_id: uuid.UUID
    levels: list[DikwLevel] = Field(min_length=1, max_length=4)


class ExamQuestion(QuestionKey):
    quiz_id: uuid.UUID
    level: str
    stem: str
    options: list[str]


class ExamQuestions(BaseModel):
    status: str  # writing, ready or failed
    questions: list[ExamQuestion]


class QuizQuestionKey(QuestionKey):
    answer: str  # the right option, for answers in the learner's own words


class QuizKey(BaseModel):
    id: uuid.UUID
    course_id: uuid.UUID
    owner_id: uuid.UUID
    class_id: uuid.UUID | None
    level: str
    questions: list[QuizQuestionKey]
