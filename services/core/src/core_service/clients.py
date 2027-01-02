"""core-service's calls to content-service and inference-service (2 s timeout, API key)."""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)


ERASE_TIMEOUT_SECONDS = 20.0  # several large books and everything made from them


class ServiceUnavailable(Exception):
    """The other service did not answer, or refused our key."""


class QuizNotFound(Exception):
    pass


class CourseNotFound(Exception):
    pass


class TooManyExams(Exception):
    """The lesson had its share of exams today."""


class CourseNotReady(Exception):
    pass


@dataclass(frozen=True, slots=True)
class QuizQuestion:
    id: uuid.UUID
    concept_id: uuid.UUID
    concept: str
    correct: int
    answer: str  # the right option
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
class Course:
    title: str
    class_id: uuid.UUID | None
    concepts: dict[uuid.UUID, str]  # those its quizzes ask about, the most important first


@dataclass(frozen=True, slots=True)
class ProfileGroup:
    members: tuple[int, ...]  # positions in the list of profiles sent
    scores: list[float]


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
                        answer=q.get("answer", ""),  # an older content-service does not send it
                        explanation=q["explanation"],
                        page=q["page"],
                    )
                    for q in data["questions"]
                ),
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("content-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def course(self, course_id: uuid.UUID) -> Course:
        try:
            resp = await self.client.get(
                f"{self.content_url}/internal/courses/{course_id}", headers=self.headers
            )
            if resp.status_code == 404:
                raise CourseNotFound
            resp.raise_for_status()
            data = resp.json()
            return Course(
                title=data["title"],
                class_id=uuid.UUID(data["class_id"]) if data["class_id"] else None,
                concepts={uuid.UUID(c["id"]): c["name"] for c in data["concepts"]},
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("content-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def write_exam(
        self, exam_id: uuid.UUID, course_id: uuid.UUID, class_id: uuid.UUID, levels: list[str]
    ) -> None:
        """Have the questions written; content-service checks that the course is the class's."""
        body = {
            "exam_id": str(exam_id),
            "course_id": str(course_id),
            "class_id": str(class_id),
            "levels": levels,
        }
        try:
            resp = await self.client.post(
                f"{self.content_url}/internal/exams", json=body, headers=self.headers
            )
            if resp.status_code == 404:
                raise CourseNotFound
            if resp.status_code == 409:
                raise CourseNotReady
            if resp.status_code == 429:
                raise TooManyExams
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("content-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def exam_questions(self, exam_id: uuid.UUID) -> tuple[str, list[dict[str, Any]]]:
        """("writing" | "ready" | "failed", the questions with their answers)."""
        try:
            resp = await self.client.get(
                f"{self.content_url}/internal/exams/{exam_id}", headers=self.headers
            )
            if resp.status_code == 404:  # the lesson was deleted
                return "failed", []
            resp.raise_for_status()
            data = resp.json()
            return data["status"], data["questions"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            log.warning("content-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def groups(self, profiles: Sequence[Sequence[float]]) -> list[ProfileGroup]:
        """Students with similar profiles, the largest group first. No ids are sent."""
        try:
            resp = await self.client.post(
                f"{self.inference_url}/predict/groups",
                json={"profiles": [list(p) for p in profiles]},
                headers=self.headers,
            )
            resp.raise_for_status()
            return [
                ProfileGroup(tuple(g["members"]), [float(s) for s in g["scores"]])
                for g in resp.json()["groups"]
            ]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            log.warning("inference-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("inference-service") from exc

    async def erase_owner(self, user_id: uuid.UUID) -> None:
        try:
            resp = await self.client.delete(
                f"{self.content_url}/internal/owners/{user_id}",
                headers=self.headers,
                timeout=ERASE_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("content-service erase failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("content-service") from exc

    async def half_lives(self, records: Sequence[tuple[int, int]]) -> list[float]:
        """Days in which each concept is half forgotten, from (right, wrong) answers on it."""
        try:
            resp = await self.client.post(
                f"{self.inference_url}/predict/review",
                json={"items": [{"right": r, "wrong": w} for r, w in records]},
                headers=self.headers,
            )
            if resp.status_code == httpx.codes.NOT_FOUND:  # no model promoted: nothing is wrong
                raise ServiceUnavailable("review model")
            resp.raise_for_status()
            return [float(p["half_life_days"]) for p in resp.json()["predictions"]]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            log.warning("inference-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("inference-service") from exc

    async def grade(self, answer: str, references: Sequence[str]) -> str:
        """ "wrong", "partial" or "right"."""
        try:
            resp = await self.client.post(
                f"{self.inference_url}/predict/grade",
                json={"items": [{"answer": answer, "references": list(references)}]},
                headers=self.headers,
            )
            resp.raise_for_status()
            return str(resp.json()["predictions"][0]["grade"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as exc:
            log.warning("inference-service call failed", extra={"error": repr(exc)[:200]})
            raise ServiceUnavailable("inference-service") from exc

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
