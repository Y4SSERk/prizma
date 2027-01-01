"""Calls to core-service with the caller's own token: classes, MI profile, unlocked levels.

core decides who belongs to a class and which level is open; content-service never reads its
tables. Nothing is remembered: a student who is removed loses the lessons at once.
"""

import logging
import uuid
from typing import Any

import httpx

log = logging.getLogger(__name__)


class CoreUnavailable(Exception):
    pass


class CoreClient:
    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/")

    async def _get(self, path: str, authorization: str) -> dict[str, Any] | None:
        """The JSON answer, or None for a 404."""
        try:
            resp = await self.client.get(
                self.base_url + path, headers={"Authorization": authorization}
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("core-service call failed", extra={"path": path, "error": repr(exc)[:200]})
            raise CoreUnavailable(path) from exc

    async def class_role(self, class_id: uuid.UUID, authorization: str) -> str | None:
        """ "teacher", "student", or None when the caller is not in the class."""
        data = await self._get(f"/classes/{class_id}", authorization)
        if data is None:
            return None
        return "teacher" if data["is_teacher"] else "student"

    async def class_profile(self, class_id: uuid.UUID, authorization: str) -> list[float] | None:
        data = await self._get(f"/classes/{class_id}/profile", authorization)
        return None if data is None else data["scores"]

    async def my_profile(self, authorization: str) -> list[float] | None:
        """None while the learner has not taken the MI test."""
        data = await self._get("/mi-test/profile", authorization)
        return None if data is None else [s["score"] for s in data["scores"]]

    async def unlocked_levels(self, course_id: uuid.UUID, authorization: str) -> set[str]:
        data = await self._get(f"/progress/{course_id}", authorization)
        return {lv["level"] for lv in (data or {"levels": []})["levels"] if lv["unlocked"]}
