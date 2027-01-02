import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class CourseCreated(BaseModel):
    course_id: uuid.UUID
    job_id: uuid.UUID
    status: str


class CourseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    status: str
    page_count: int | None
    top_intelligences: list[str]
    concept_source: str | None
    error: str | None
    created_at: datetime


class CourseDetail(CourseOut):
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
