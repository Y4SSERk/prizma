"""core-service's calls to content-service and inference-service (2 s timeout, API key)."""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)


class ServiceUnavailable(Exception):
    """The other service did not answer, or refused our key."""


class QuizNotFound(Exception):
    pass


@dataclass(frozen=True, slots=True)
class QuizQuestion:
    id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    correct: int
    explanation: str
    page: int


@dataclass(frozen=True, slots=True)
class Quiz:
    id: uuid.UUID
    course_id: uuid.UUID
    owner_id: uuid.UUID
    class_id: uuid.UUID | None
    level: str
    questions: tuple[QuizQuestion, ...]


@dataclass(frozen=True, slots=True)
class MasteryEstimate:
    p: float
    prediction_id: str | None
    model_version: str


class ServiceClients:
    def __init__(
        self, client: httpx.AsyncClient, content_url: str, inference_url: str, api_key: str
    ) -> None:
        self.client = client
        self.content_url = content_url.rstrip("/")
        self.inference_url = inference_url.rstrip("/")
        self.headers = {"X-API-Key": api_key}

    async def quiz(self, quiz_id: uuid.UUID) -> Quiz:
        """The quiz with its answers: never sent to the browser as it is."""
        try:
            resp = await self.client.get(
                f"{self.content_url}/internal/quizzes/{quiz_id}", headers=self.headers
            )
            if resp.status_code == 404:
                raise QuizNotFound
            resp.raise_for_status()
            data = resp.json()
            return Quiz(
                id=uuid.UUID(data["id"]),
                course_id=uuid.UUID(data["course_id"]),
                owner_id=uuid.UUID(data["owner_id"]),
                class_id=uuid.UUID(data["class_id"]) if data["class_id"] else None,
                level=data["level"],
                questions=tuple(
                    QuizQuestion(
                        id=uuid.UUID(q["id"]),
                        concept_id=uuid.UUID(q["concept_id"]),
                        concept=q["concept"],
                        correct=q["correct"],
                        explanation=q["explanation"],
                        page=q["page"],
                    )
                    for q in data["questions"]
                ),
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("content-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def erase_owner(self, user_id: uuid.UUID) -> None:
        try:
            resp = await self.client.delete(
                f"{self.content_url}/internal/owners/{user_id}", headers=self.headers
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("content-service erase failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def mastery(self, features: Sequence[Sequence[float]]) -> list[MasteryEstimate]:
        try:
            resp = await self.client.post(
                f"{self.inference_url}/predict/mastery",
                json={"items": [list(f) for f in features]},
                headers=self.headers,
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return [
                MasteryEstimate(float(p["p"]), p["id"], str(data["model_version"]))
                for p in data["predictions"]
            ]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            log.warning("inference-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("inference-service") from exc
